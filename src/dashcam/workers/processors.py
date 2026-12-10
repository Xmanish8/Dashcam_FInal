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
    """Fail clearly until the two required ONNX weights are provided."""

    def __init__(self, project_root: Path) -> None:
        expected = (
            project_root
            / "assets"
            / "models"
            / "drowsiness"
            / "face_detection_short_range.onnx",
            project_root
            / "assets"
            / "models"
            / "drowsiness"
            / "face_mesh_Nx3x192x192.onnx",
        )
        missing = [str(path) for path in expected if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing DMS model asset(s): "
                + ", ".join(missing)
            )
        raise RuntimeError(
            "The existing drowsiness runner owns its USB camera; a frame-only "
            "adapter is not available yet."
        )

    def process(self, frame: np.ndarray) -> np.ndarray:
        return frame

    def close(self) -> None:
        return None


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
