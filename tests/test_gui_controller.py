import threading
import time
import unittest
from pathlib import Path

import numpy as np

from dashcam.cameras.capture import CaptureStatus, LatestFrameSlot
from dashcam.cameras.interfaces import CameraRole
from dashcam.gui.controller import ModeController
from dashcam.gui.state import GuiState, Screen
from dashcam.runtime import ModelState, ModeRuntime, ModeState, VALID_TRANSITIONS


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
        self.frames.publish(np.zeros((2, 2, 3), dtype=np.uint8))

    def stop(self):
        self.stops += 1
        self.status = CaptureStatus.STOPPED


class FakeServices:
    def __init__(self):
        self.csi = FakeService()
        self.usb = FakeService()

    def for_role(self, role):
        return (
            self.usb
            if role is CameraRole.DRIVE_FACING_USB
            else self.csi
        )


class FakeProcessor:
    def process(self, frame):
        return frame.copy()

    def close(self):
        return None


class GuiControllerTests(unittest.TestCase):
    def test_allowed_mode_state_transitions_are_explicit(self):
        self.assertEqual(
            VALID_TRANSITIONS[ModeState.OFF],
            {ModeState.STARTING},
        )
        self.assertEqual(
            VALID_TRANSITIONS[ModeState.ERROR],
            {ModeState.STOPPING},
        )
        self.assertIn(ModeState.RUNNING, VALID_TRANSITIONS[ModeState.STARTING])
        self.assertIn(ModeState.ERROR, VALID_TRANSITIONS[ModeState.RUNNING])
        self.assertIn(ModeState.OFF, VALID_TRANSITIONS[ModeState.STOPPING])

    def test_parking_key_toggles_on_then_returns_to_road(self):
        services = FakeServices()
        runtime = self._runtime(services)
        controller = ModeController(runtime, GuiState())
        try:
            controller.activate(Screen.ROAD_FACING)
            self._wait_for_state(runtime, Screen.ROAD_FACING, ModeState.RUNNING)

            self.assertTrue(controller.handle_key(ord("p")))
            self._wait_for_state(runtime, Screen.PARKING, ModeState.RUNNING)
            self.assertIs(runtime.selected_mode, Screen.PARKING)
            self.assertEqual(services.csi.starts, 1)

            self.assertTrue(controller.handle_key(ord("P")))
            self._wait_for_state(runtime, Screen.ROAD_FACING, ModeState.RUNNING)
            self.assertIs(runtime.selected_mode, Screen.ROAD_FACING)
            self.assertEqual(services.csi.starts, 1)
            self.assertEqual(services.csi.stops, 0)
        finally:
            runtime.shutdown()
        self.assertEqual(services.csi.stops, 1)

    def test_parking_key_during_transition_and_repeated_click_are_ignored(self):
        services = FakeServices()
        factory_entered = threading.Event()
        allow_factory = threading.Event()

        def delayed_factory(_root):
            factory_entered.set()
            allow_factory.wait(1)
            return FakeProcessor()

        runtime = self._runtime(
            services,
            {
                Screen.PARKING: delayed_factory,
            },
        )
        controller = ModeController(runtime, GuiState())
        try:
            self.assertTrue(controller.handle_key(ord("p")))
            self.assertTrue(factory_entered.wait(1))
            self.assertTrue(controller.handle_key(ord("p")))
            self.assertFalse(controller.activate(Screen.PARKING))
            self.assertIs(runtime.selected_mode, Screen.PARKING)
            allow_factory.set()
            self._wait_for_state(runtime, Screen.PARKING, ModeState.RUNNING)
            self.assertIs(runtime.selected_mode, Screen.PARKING)
        finally:
            allow_factory.set()
            runtime.shutdown()

    def test_parking_button_and_key_share_toggle_behavior(self):
        services = FakeServices()
        state = GuiState()
        runtime = self._runtime(services)
        controller = ModeController(runtime, state)
        try:
            self.assertTrue(controller.activate(Screen.PARKING))
            self.assertIs(state.screen, Screen.PARKING)
            self._wait_for_state(runtime, Screen.PARKING, ModeState.RUNNING)

            self.assertTrue(controller.activate(Screen.PARKING))
            self._wait_for_state(runtime, Screen.ROAD_FACING, ModeState.RUNNING)
            self.assertIs(runtime.selected_mode, Screen.ROAD_FACING)
            self.assertIs(state.screen, Screen.ROAD_FACING)
        finally:
            runtime.shutdown()

    def test_worker_error_is_delivered_as_mode_and_model_status(self):
        services = FakeServices()
        from dashcam.workers.processors import DrowsinessProcessor

        runtime = self._runtime(
            services,
            {Screen.DRIVE_FACING: DrowsinessProcessor},
        )
        controller = ModeController(runtime, GuiState())
        try:
            controller.activate(Screen.DRIVE_FACING)
            deadline = time.monotonic() + 2
            snapshot = runtime.snapshot(Screen.DRIVE_FACING)
            while (
                snapshot.mode_state is not ModeState.ERROR
                and time.monotonic() < deadline
            ):
                time.sleep(0.005)
                snapshot = runtime.snapshot(Screen.DRIVE_FACING)

            self.assertIs(snapshot.mode_state, ModeState.ERROR)
            self.assertIs(snapshot.model_state, ModelState.UNAVAILABLE)
            self.assertIn("face_detection_short_range.onnx", snapshot.error)
            self.assertIn("face_mesh_Nx3x192x192.onnx", snapshot.error)
        finally:
            controller.back()
            self._wait_for_state(runtime, Screen.DRIVE_FACING, ModeState.OFF)
            runtime.shutdown()

    @staticmethod
    def _runtime(services, overrides=None):
        factories = {
            mode: (lambda _root: FakeProcessor())
            for mode in (Screen.ROAD_FACING, Screen.DRIVE_FACING, Screen.PARKING)
        }
        if overrides:
            factories.update(overrides)
        return ModeRuntime(Path("."), services, factories)

    @staticmethod
    def _wait_for_state(runtime, mode, state, timeout=2):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if runtime.snapshot(mode).mode_state is state:
                return
            time.sleep(0.005)
        raise AssertionError(f"Timed out waiting for {mode.value} {state.value}")


if __name__ == "__main__":
    unittest.main()
