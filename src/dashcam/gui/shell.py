"""Compact OpenCV GUI for mode selection, live frames, and runtime status."""

from dataclasses import dataclass
from pathlib import Path
from textwrap import wrap

import cv2
import numpy as np

from ..runtime import FEATURE_MODES, ModeRuntime, ModeSnapshot, ModeState
from .controller import ModeController
from .state import GuiState, Screen
from ..mobile.server import MobileDashboardServer

WINDOW_NAME = "Raspberry Pi ADAS Dashcam"
WIDTH = 800
HEIGHT = 480
# FULLSCREEN_1024X600_V1: logical canvas is scaled to this display.
DISPLAY_WIDTH = 1024
DISPLAY_HEIGHT = 600
BACKGROUND = (25, 30, 36)
PANEL = (39, 47, 56)
TEXT = (242, 245, 248)
MUTED = (174, 187, 198)
ACCENT = (43, 157, 212)
ACTIVE = (28, 125, 75)
ERROR = (45, 50, 200)

MODE_LABELS = {
    Screen.ROAD_FACING: "Road Facing",
    Screen.DRIVE_FACING: "Drive Facing",
    Screen.PARKING: "Parking",
}


@dataclass(frozen=True)
class Button:
    bounds: tuple[int, int, int, int]
    mode: Screen

    def contains(self, x: int, y: int) -> bool:
        left, top, right, bottom = self.bounds
        return left <= x <= right and top <= y <= bottom


class AdasGuiShell:
    """Keep rendering and input on the GUI thread; runtime work stays in workers."""

    def __init__(self, runtime: ModeRuntime | None = None) -> None:
        self.state = GuiState()
        self._buttons: list[Button] = []
        self._closed = False
        project_root = Path(__file__).resolve().parents[3]
        self._runtime = runtime or ModeRuntime(project_root)
        self._controller = ModeController(self._runtime, self.state)

    def _mode_buttons(self, frame: np.ndarray) -> None:
        self._buttons = []
        gap = 12
        width = (WIDTH - 48 - gap * 2) // 3
        selected = self._runtime.selected_mode
        for index, mode in enumerate(FEATURE_MODES):
            left = 24 + index * (width + gap)
            bounds = (left, 18, left + width, 68)
            snapshot = self._runtime.snapshot(mode)
            color = (
                ERROR if snapshot.mode_state is ModeState.ERROR
                else ACTIVE if selected is mode
                else ACCENT
            )
            cv2.rectangle(frame, bounds[:2], bounds[2:], color, -1, cv2.LINE_AA)
            cv2.rectangle(
                frame, bounds[:2], bounds[2:], (102, 194, 235), 1, cv2.LINE_AA
            )
            label = MODE_LABELS[mode]
            size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)[0]
            x = left + (width - size[0]) // 2
            y = bounds[1] + (bounds[3] - bounds[1] + size[1]) // 2
            cv2.putText(
                frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, TEXT, 2, cv2.LINE_AA,
            )
            self._buttons.append(Button(bounds, mode))

    @staticmethod
    def _fit_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
        source_height, source_width = frame.shape[:2]
        scale = min(width / source_width, height / source_height)
        fitted_width = max(1, int(source_width * scale))
        fitted_height = max(1, int(source_height * scale))
        resized = cv2.resize(frame, (fitted_width, fitted_height))
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        left = (width - fitted_width) // 2
        top = (height - fitted_height) // 2
        canvas[top:top + fitted_height, left:left + fitted_width] = resized
        return canvas

    def _draw_camera_panel(
        self,
        frame: np.ndarray,
        mode: Screen | None,
        snapshot: ModeSnapshot | None,
    ) -> None:
        bounds = (24, 88, 536, 438)
        cv2.rectangle(frame, bounds[:2], bounds[2:], PANEL, -1, cv2.LINE_AA)
        if mode is None:
            message = "Select a mode to start its camera"
            color = MUTED
        else:
            image = self._runtime.latest_frame(mode)
            if image is not None:
                preview = self._fit_frame(image.frame, 504, 344)
                panel = frame[91:435, 27:533]

                preview = cv2.resize(
                    preview,
                    (panel.shape[1], panel.shape[0]),
                    interpolation=cv2.INTER_AREA
                )

                panel[:] = preview
                return
            if snapshot is not None and snapshot.mode_state is ModeState.ERROR:
                message = "Camera or feature unavailable"
                color = (100, 190, 245)
            elif snapshot is not None and snapshot.mode_state is ModeState.STARTING:
                message = "Starting camera and feature..."
                color = MUTED
            else:
                message = "No camera frame available"
                color = MUTED
        size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
        x = bounds[0] + (bounds[2] - bounds[0] - size[0]) // 2
        y = bounds[1] + (bounds[3] - bounds[1] + size[1]) // 2
        cv2.putText(
            frame, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color, 1, cv2.LINE_AA,
        )

    def _draw_status(
        self,
        frame: np.ndarray,
        mode: Screen | None,
        snapshot: ModeSnapshot | None,
    ) -> None:
        x, y = 552, 96
        cv2.putText(
            frame, "MODE STATE", (x, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, TEXT, 2, cv2.LINE_AA,
        )
        y += 30
        mode_states = [self._runtime.snapshot(item) for item in FEATURE_MODES]
        for item, item_snapshot in zip(FEATURE_MODES, mode_states):
            line = f"{MODE_LABELS[item]}: {item_snapshot.mode_state.value}"
            cv2.putText(
                frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.43, MUTED, 1, cv2.LINE_AA,
            )
            y += 24
        y += 8
        cv2.putText(
            frame, "CURRENT MODE", (x, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.45, TEXT, 1, cv2.LINE_AA,
        )
        y += 25
        details = (
            [
                f"Camera: {snapshot.camera_state}",
                f"Model: {snapshot.model_state.value}",
            ]
            if snapshot is not None
            else ["Camera: OFF", "Model: OFF"]
        )
        if snapshot is not None and snapshot.capture_fps is not None:
            details.append(f"Capture: {snapshot.capture_fps:.1f} FPS")
        if snapshot is not None and snapshot.inference_ms is not None:
            details.append(f"Feature: {snapshot.inference_ms:.0f} ms")
        if snapshot is not None and snapshot.inference_fps is not None:
            details.append(f"Worker: {snapshot.inference_fps:.1f} FPS")
        for line in details:
            cv2.putText(
                frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.40, MUTED, 1, cv2.LINE_AA,
            )
            y += 22
        if snapshot is not None and snapshot.error:
            y += 5
            for line in wrap(f"Error: {snapshot.error}", width=31):
                if y > HEIGHT - 54:
                    break
                cv2.putText(
                    frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (100, 190, 245), 1, cv2.LINE_AA,
                )
                y += 19
            if y <= HEIGHT - 45:
                cv2.putText(
                    frame, "Select this mode to stop/reset",
                    (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.32, MUTED, 1, cv2.LINE_AA,
                )
        if mode is not None and mode is Screen.ROAD_FACING:
            cv2.putText(
                frame, "Lane overlay: status shown on camera preview",
                (x, HEIGHT - 45), cv2.FONT_HERSHEY_SIMPLEX,
                0.34, MUTED, 1, cv2.LINE_AA,
            )
        cv2.putText(
            frame, "P: toggle parking  |  Q: exit",
            (24, HEIGHT - 13), cv2.FONT_HERSHEY_SIMPLEX,
            0.38, MUTED, 1, cv2.LINE_AA,
        )

    def _render(self) -> np.ndarray:
        selected = self._runtime.selected_mode
        self.state.show(selected if selected is not None else Screen.HOME)
        display_mode = self._runtime.display_mode
        frame = np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)
        self._mode_buttons(frame)
        current_snapshot = (
            self._runtime.snapshot(display_mode)
            if display_mode is not None
            else None
        )
        self._draw_camera_panel(frame, display_mode, current_snapshot)
        self._draw_status(frame, display_mode, current_snapshot)
        return frame

    def _activate(self, mode: Screen) -> None:
        self._controller.activate(mode)

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _data: object) -> None:
        if event != cv2.EVENT_LBUTTONUP:
            return
        # Convert fullscreen display coordinates to logical canvas coordinates.
        x = int(x * WIDTH / DISPLAY_WIDTH)
        y = int(y * HEIGHT / DISPLAY_HEIGHT)
        for button in self._buttons:
            if button.contains(x, y):
                self._activate(button.mode)
                return

    def _handle_key(self, key: int) -> bool:
        return self._controller.handle_key(key)

    def run(self) -> None:
        mobile_server = None
        try:
            try:
                mobile_server = MobileDashboardServer(self._runtime)
                mobile_server.start()
            except Exception as exc:
                print(
                    f"[ADAS MOBILE] Dashboard could not start: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                mobile_server = None

            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(
                WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
            )
            cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)
            while not self._closed:
                logical_frame = self._render()
                fullscreen_frame = cv2.resize(
                    logical_frame,
                    (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                    interpolation=cv2.INTER_LINEAR,
                )
                cv2.imshow(WINDOW_NAME, fullscreen_frame)
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                self._closed = not self._handle_key(cv2.waitKey(30) & 0xFF)
        finally:
            try:
                if mobile_server is not None:
                    mobile_server.stop()
            finally:
                try:
                    self._runtime.shutdown()
                finally:
                    cv2.destroyAllWindows()
