"""Frame-based adapters for feature runners whose assets and APIs are confirmed."""

from __future__ import annotations

import gc
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class RoadProcessor:
    """Reuse the traffic-light ONNX detector on service-owned CSI frames."""

    def __init__(self, project_root: Path) -> None:
        import cv2
        from ..features.road.traffic_lights import traffic_sign_pi4_onnx_prod

        self._cv2 = cv2
        model_path = (
            project_root / "assets" / "models" / "traffic_lights" / "best.onnx"
        )
        if not model_path.is_file():
            raise FileNotFoundError(f"Traffic-light model is missing: {model_path}")
        self._runner = traffic_sign_pi4_onnx_prod
        self._detector = self._runner.Detector(model_path)

    def process(self, frame: np.ndarray) -> np.ndarray:
        cv2 = self._cv2
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detections, _ = self._detector.infer(rgb)
        output = frame.copy()
        self._runner.draw(output, detections)
        cv2.putText(
            output,
            "Traffic lights active; segmentation is not connected",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return output

    def close(self) -> None:
        del self._detector
        del self._runner


class DrowsinessProcessor:
    "BlazeFace + Face Mesh DMS adapter for frames from the shared USB service."

    LEFT_EYE = (33, 133, 160, 144, 158, 153)
    RIGHT_EYE = (362, 263, 387, 373, 385, 380)

    def __init__(self, project_root: Path) -> None:
        import importlib
        import sys
        from importlib.util import module_from_spec, spec_from_file_location

        import cv2
        import onnxruntime as ort

        self._cv2 = cv2
        self._detector = None
        self._mesher = None

        detector_path = (
            project_root / "assets" / "models" / "drowsiness"
            / "face_detection_short_range.onnx"
        )
        mesh_path = (
            project_root / "assets" / "models" / "drowsiness"
            / "face_mesh_Nx3x192x192.onnx"
        )
        missing = [
            str(path) for path in (detector_path, mesh_path)
            if not path.is_file() or path.stat().st_size < 100_000
        ]
        if missing:
            raise FileNotFoundError(
                "Missing or incomplete DMS model asset(s): " + ", ".join(missing)
            )

        backend = (
            project_root / "src" / "dashcam" / "features" / "driver"
            / "drowsiness" / "face_mesh_onnx"
        )
        package_name = "dashcam_dms_face_models"
        package_init = backend / "models" / "__init__.py"
        if not package_init.is_file():
            raise FileNotFoundError(
                f"DMS ONNX backend is incomplete: {package_init}"
            )

        # Load the bundled backend under a unique package name so unrelated
        # top-level packages named "models" cannot shadow it.
        if package_name not in sys.modules:
            spec = spec_from_file_location(
                package_name,
                package_init,
                submodule_search_locations=[str(backend / "models")],
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not load DMS backend: {package_init}")
            package = module_from_spec(spec)
            sys.modules[package_name] = package
            spec.loader.exec_module(package)

        blazeface_mod = importlib.import_module(
            f"{package_name}.blazeface"
        )
        onnx_model_mod = importlib.import_module(
            f"{package_name}.onnx_model"
        )

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3

        detector_type = blazeface_mod.BlazeFace
        self._detector = detector_type.__new__(detector_type)
        self._detector.session = ort.InferenceSession(
            str(detector_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._detector.input_name = (
            self._detector.session.get_inputs()[0].name
        )
        self._detector.anchors = blazeface_mod._generate_face_anchors()

        mesh_type = onnx_model_mod.FaceMesh
        self._mesher = mesh_type.__new__(mesh_type)
        self._mesher.session = ort.InferenceSession(
            str(mesh_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        mesh_input = self._mesher.session.get_inputs()[0]
        self._mesher.input_name = mesh_input.name
        self._mesher.input_size = int(mesh_input.shape[2])
        self._mesher.num_landmarks = int(
            self._mesher.session.get_outputs()[0].shape[1]
        )

        # Bound the Pi 4 workload to approximately 4 DMS inferences per second.
        self._inference_period = 0.25
        self._next_inference = 0.0
        self._face_threshold = 0.50
        self._ear_threshold = 0.22
        self._closed_seconds = 0.80
        self._reset_seconds = 0.60

        self._closed_since: float | None = None
        self._open_since: float | None = None
        self._alert = False
        self._state = "NO FACE"
        self._ear: float | None = None
        self._points = None
        self._bbox = None
        self._error: str | None = None

    @staticmethod
    def _eye_ratio(points: np.ndarray, eye: tuple[int, ...]) -> float | None:
        a, b, upper1, lower1, upper2, lower2 = (
            points[index, :2] for index in eye
        )
        horizontal = float(np.linalg.norm(a - b))
        if horizontal < 1e-5:
            return None
        return float(
            (
                np.linalg.norm(upper1 - lower1)
                + np.linalg.norm(upper2 - lower2)
            ) / (2.0 * horizontal)
        )

    def _infer(self, frame: np.ndarray, now: float) -> None:
        bboxes, keypoints, _scores = self._detector.detect(
            frame, threshold=self._face_threshold
        )

        points = None
        bbox = None
        current_ear = None

        if len(bboxes):
            bbox = bboxes[0].astype(np.int32)
            landmarks, scores = self._mesher.predict(
                frame,
                bboxes[:1],
                margin=0.25,
                keypoints=keypoints[:1],
            )
            if len(scores) and float(scores[0]) >= self._face_threshold:
                points = landmarks[0]
                left = self._eye_ratio(points, self.LEFT_EYE)
                right = self._eye_ratio(points, self.RIGHT_EYE)
                if left is not None and right is not None:
                    current_ear = (left + right) / 2.0

        self._points = points
        self._bbox = bbox
        self._ear = current_ear
        self._error = None

        if current_ear is None:
            self._closed_since = None
            self._open_since = None
            self._alert = False
            self._state = "NO FACE"
        elif current_ear < self._ear_threshold:
            if self._closed_since is None:
                self._closed_since = now
            self._open_since = None
            self._alert = (
                now - self._closed_since
            ) >= self._closed_seconds
            self._state = "DROWSY" if self._alert else "EYES CLOSED"
        else:
            self._closed_since = None
            if self._alert:
                if self._open_since is None:
                    self._open_since = now
                if now - self._open_since >= self._reset_seconds:
                    self._alert = False
            else:
                self._open_since = None
            self._state = "DROWSY" if self._alert else "AWAKE"

    def process(self, frame: np.ndarray) -> np.ndarray:
        import time

        now = time.monotonic()
        if now >= self._next_inference:
            self._next_inference = now + self._inference_period
            try:
                self._infer(frame, now)
            except Exception as exc:
                self._state = "DMS INFERENCE ERROR"
                self._error = f"{type(exc).__name__}: {exc}"
                self._points = None
                self._bbox = None
                self._ear = None

        cv2 = self._cv2
        output = frame.copy()

        if self._bbox is not None:
            x1, y1, x2, y2 = self._bbox.tolist()
            cv2.rectangle(
                output, (x1, y1), (x2, y2), (255, 180, 0), 1
            )

        if self._points is not None:
            for eye in (self.LEFT_EYE, self.RIGHT_EYE):
                for index in eye:
                    x, y = self._points[index, :2]
                    if np.isfinite(x) and np.isfinite(y):
                        cv2.circle(
                            output, (int(x), int(y)), 2,
                            (0, 255, 255), -1,
                        )

        color = (0, 0, 255) if self._alert else (0, 220, 0)
        ear_text = (
            f"EAR {self._ear:.3f}" if self._ear is not None else "EAR --"
        )
        cv2.putText(
            output,
            f"DRIVER: {self._state}  {ear_text}",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

        if self._error:
            cv2.putText(
                output,
                self._error[:90],
                (8, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        return output

    def close(self) -> None:
        # Dropping session-owning objects releases their ONNX Runtime sessions.
        self._detector = None
        self._mesher = None

class ParkingProcessor:
    """Lazily load the retained YOLO weights and reuse parking runner helpers."""

    def __init__(self, project_root: Path) -> None:
        from ..features.parking import parking_live_gui as runner
        from ultralytics import YOLO
        import cv2

        self._cv2 = cv2
        model_path = project_root / "assets" / "models" / "parking" / "yolov8n.pt"
        if not model_path.is_file():
            raise FileNotFoundError(f"Parking model is missing: {model_path}")
        self._runner = runner
        self._model = YOLO(str(model_path))
        self._args = SimpleNamespace(
            imgsz=416,
            conf=0.40,
            min_area=500,
            wall_check=False,
            wall_threshold=8000,
        )
        self._frame_count = 0
        self._detections = []

    def process(self, frame: np.ndarray) -> np.ndarray:
        runner = self._runner
        cv2 = self._cv2
        self._frame_count += 1
        if not self._detections or (self._frame_count - 1) % 5 == 0:
            self._detections = runner.run_yolo(self._model, frame, self._args)

        height, width = frame.shape[:2]
        roi = runner.get_roi(width, height)
        output = frame.copy()
        runner.draw_parking_zones(output, roi)
        in_roi = []
        for detection in self._detections:
            x1, y1, x2, y2, confidence, _, name = detection
            center_x = (x1 + x2) // 2
            bottom_y = min(height - 1, y2)
            if not runner.point_in_roi(center_x, bottom_y, roi):
                continue
            zone = runner.get_zone(bottom_y, height)
            color = runner.ZONE_INFO[zone]["color"]
            in_roi.append(zone)
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            cv2.circle(output, (center_x, bottom_y), 4, color, -1, cv2.LINE_AA)
            cv2.putText(
                output,
                f"{name} {confidence:.2f} | {zone}",
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                color,
                2,
                cv2.LINE_AA,
            )

        if in_roi:
            closest_zone = max(in_roi, key=lambda zone: (
                "FAR", "MID", "NEAR", "CRITICAL"
            ).index(zone))
            status, status_color = (
                f"OBJECT IN ROI: {closest_zone}",
                runner.ZONE_INFO[closest_zone]["color"],
            )
        else:
            status, status_color = (
                "CLEAR - NO DETECTED OBJECT IN ROI",
                (0, 200, 0),
            )
        cv2.rectangle(output, (0, 0), (width, 30), (20, 20, 20), -1)
        cv2.putText(
            output, status, (10, 21), cv2.FONT_HERSHEY_SIMPLEX,
            0.50, status_color, 2, cv2.LINE_AA,
        )
        return output

    def close(self) -> None:
        self._detections.clear()
        del self._model
        del self._runner
        gc.collect()
