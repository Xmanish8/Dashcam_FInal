import threading
import time
import unittest
from pathlib import Path

import numpy as np

from dashcam.cameras.capture import (
    CameraCaptureService,
    CameraServices,
    CaptureStatus,
    LatestFrameSlot,
)
from dashcam.cameras.interfaces import CameraRole
from dashcam.gui.state import Screen
from dashcam.runtime import ModeRuntime
from dashcam.workers.frame_worker import FrameWorker, WorkerStatus
from dashcam.workers.processors import DrowsinessProcessor


class FakeCameraSession:
    def __init__(self):
        self.stopped = threading.Event()
        self.value = 0

    def start(self):
        return None

    def read(self):
        if self.stopped.wait(0.005):
            return None
        self.value += 1
        return np.full((1, 1, 1), self.value, dtype=np.uint8)

    def stop(self):
        self.stopped.set()


class FakeService:
    def __init__(self):
        self.frames = LatestFrameSlot()
        self.status = CaptureStatus.STOPPED
        self.error = None
        self.capture_fps = None
        self.starts = 0
        self.stops = 0

    def start(self):
        self.starts += 1
        self.status = CaptureStatus.RUNNING
        self.frames.publish(np.zeros((1, 1, 1), dtype=np.uint8))

    def stop(self):
        self.stops += 1
        self.status = CaptureStatus.STOPPED


class CopyProcessor:
    def __init__(self, closed=None):
        self.closed = closed

    def process(self, frame):
        return frame.copy()

    def close(self):
        if self.closed is not None:
            self.closed.set()


class CameraWorkerTests(unittest.TestCase):
    def test_latest_frame_slot_replaces_old_and_returns_a_copy(self):
        slot = LatestFrameSlot()
        slot.publish(np.array([1]))
        slot.publish(np.array([2]))

        snapshot = slot.latest()
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.sequence, 2)
        snapshot.frame[0] = 9
        self.assertEqual(slot.latest().frame[0], 2)
        self.assertIsNone(slot.latest(after_sequence=2))

    def test_road_and_parking_roles_share_one_csi_service(self):
        csi = FakeService()
        usb = FakeService()
        services = CameraServices(csi, usb)

        self.assertIs(
            services.for_role(CameraRole.ROAD_FACING_CSI),
            services.for_role(CameraRole.PARKING_CSI),
        )
        self.assertIs(services.for_role(CameraRole.DRIVE_FACING_USB), usb)

    def test_capture_service_releases_session_and_is_idempotent(self):
        sessions = []

        def create_session():
            session = FakeCameraSession()
            sessions.append(session)
            return session

        service = CameraCaptureService("fake", create_session)
        service.start()
        deadline = time.monotonic() + 1
        while service.frames.latest() is None and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertIsNotNone(service.frames.latest())
        self.assertEqual(service.status, CaptureStatus.RUNNING)

        service.stop()
        service.stop()
        self.assertTrue(sessions[0].stopped.is_set())
        self.assertEqual(service.status, CaptureStatus.STOPPED)

    def test_worker_skips_superseded_frames_and_closes_processor(self):
        slot = LatestFrameSlot()
        entered = threading.Event()
        release = threading.Event()
        closed = threading.Event()
        processed = []

        class SlowProcessor(CopyProcessor):
            def process(self, frame):
                processed.append(int(frame[0]))
                if len(processed) == 1:
                    entered.set()
                    release.wait(1)
                return frame.copy()

        worker = FrameWorker(
            "test",
            slot,
            lambda: SlowProcessor(closed),
            stop_timeout=2,
        )
        worker.start()
        slot.publish(np.array([1]))
        self.assertTrue(entered.wait(1))
        slot.publish(np.array([2]))
        slot.publish(np.array([3]))
        release.set()
        deadline = time.monotonic() + 1
        while len(processed) < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        worker.stop()

        self.assertEqual(processed, [1, 3])
        self.assertTrue(closed.is_set())
        self.assertEqual(worker.status, WorkerStatus.STOPPED)

    def test_mode_runtime_lazily_starts_parking_and_reuses_csi(self):
        csi = FakeService()
        usb = FakeService()
        created = {screen: 0 for screen in (
            Screen.ROAD_FACING, Screen.DRIVE_FACING, Screen.PARKING
        )}

        def factory_for(screen):
            def factory(_project_root: Path):
                created[screen] += 1
                return CopyProcessor()
            return factory

        runtime = ModeRuntime(
            Path("."),
            CameraServices(csi, usb),
            {
                screen: factory_for(screen)
                for screen in created
            },
        )
        try:
            self.assertEqual(created[Screen.PARKING], 0)
            runtime.select(Screen.ROAD_FACING)
            self._wait_for(
                lambda: runtime.snapshot(Screen.ROAD_FACING).mode_state.value
                == "RUNNING"
            )
            self.assertEqual(created[Screen.ROAD_FACING], 1)

            runtime.select(Screen.PARKING)
            self._wait_for(
                lambda: runtime.snapshot(Screen.PARKING).mode_state.value
                == "RUNNING"
            )
            self.assertEqual(created[Screen.PARKING], 1)
            self.assertEqual(csi.starts, 1)
            self.assertEqual(csi.stops, 0)

            runtime.select(Screen.ROAD_FACING)
            self._wait_for(
                lambda: runtime.snapshot(Screen.ROAD_FACING).mode_state.value
                == "RUNNING"
            )
            self.assertEqual(created[Screen.ROAD_FACING], 2)
            self.assertEqual(csi.starts, 1)
            self.assertEqual(csi.stops, 0)
        finally:
            runtime.shutdown()
        self.assertEqual(csi.stops, 1)

    def test_switching_to_drive_stops_csi_before_starting_usb(self):
        csi = FakeService()
        usb = FakeService()
        created = {Screen.ROAD_FACING: 0, Screen.DRIVE_FACING: 0}

        def factory_for(screen):
            def factory(_project_root: Path):
                created[screen] += 1
                return CopyProcessor()
            return factory

        runtime = ModeRuntime(
            Path("."),
            CameraServices(csi, usb),
            {screen: factory_for(screen) for screen in created},
        )
        try:
            runtime.select(Screen.ROAD_FACING)
            self._wait_for(
                lambda: runtime.snapshot(Screen.ROAD_FACING).mode_state.value
                == "RUNNING"
            )
            runtime.select(Screen.DRIVE_FACING)
            self._wait_for(
                lambda: runtime.snapshot(Screen.DRIVE_FACING).mode_state.value
                == "RUNNING"
            )
            self.assertEqual(created[Screen.DRIVE_FACING], 1)
            self.assertEqual(csi.stops, 1)
            self.assertEqual(usb.starts, 1)
        finally:
            runtime.shutdown()
        self.assertEqual(usb.stops, 1)

    def test_drowsiness_worker_reports_both_missing_model_paths(self):
        project_root = Path(__file__).resolve().parents[1]

        with self.assertRaises(FileNotFoundError) as error:
            DrowsinessProcessor(project_root)

        message = str(error.exception)
        self.assertIn("face_detection_short_range.onnx", message)
        self.assertIn("face_mesh_Nx3x192x192.onnx", message)

    @staticmethod
    def _wait_for(predicate, timeout=2):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            time.sleep(0.005)
        if not predicate():
            raise AssertionError("Timed out waiting for background transition")


if __name__ == "__main__":
    unittest.main()
