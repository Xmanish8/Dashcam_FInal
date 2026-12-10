"""Thread-safe mode state and asynchronous camera/worker lifecycle control."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

from .cameras.capture import CameraCaptureService, CameraServices, CaptureStatus
from .cameras.interfaces import CameraRole
from .gui.state import Screen
from .workers.frame_worker import FrameProcessor, FrameWorker, WorkerStatus
from .workers.processors import (
    DrowsinessProcessor,
    ParkingProcessor,
    RoadProcessor,
)

logger = logging.getLogger(__name__)

FEATURE_MODES = (
    Screen.ROAD_FACING,
    Screen.DRIVE_FACING,
    Screen.PARKING,
)


class ModeState(Enum):
    OFF = "OFF"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    ERROR = "ERROR"


class ModelState(Enum):
    OFF = "OFF"
    LOADING = "LOADING"
    READY = "READY"
    UNAVAILABLE = "UNAVAILABLE"
    ERROR = "ERROR"


VALID_TRANSITIONS = {
    ModeState.OFF: {ModeState.STARTING},
    ModeState.STARTING: {ModeState.RUNNING, ModeState.STOPPING, ModeState.ERROR},
    ModeState.RUNNING: {ModeState.STOPPING, ModeState.ERROR},
    ModeState.STOPPING: {ModeState.OFF, ModeState.ERROR},
    ModeState.ERROR: {ModeState.STOPPING},
}

PROCESSOR_FACTORIES: dict[Screen, Callable[[Path], FrameProcessor]] = {
    Screen.ROAD_FACING: RoadProcessor,
    Screen.DRIVE_FACING: DrowsinessProcessor,
    Screen.PARKING: ParkingProcessor,
}


@dataclass(frozen=True)
class ModeSnapshot:
    mode: Screen
    mode_state: ModeState
    camera_state: str
    model_state: ModelState
    capture_fps: float | None
    inference_ms: float | None
    inference_fps: float | None
    error: str | None


class ModeRuntime:
    """Serialize mode changes away from the GUI thread and prevent camera overlap."""

    def __init__(
        self,
        project_root: Path,
        camera_services: CameraServices | None = None,
        processor_factories: (
            dict[Screen, Callable[[Path], FrameProcessor]] | None
        ) = None,
    ) -> None:
        self._project_root = project_root
        if camera_services is None:
            from .cameras.backends import create_default_camera_services

            camera_services = create_default_camera_services()
        self._camera_services = camera_services
        self._processor_factories = (
            processor_factories
            if processor_factories is not None
            else PROCESSOR_FACTORIES
        )
        self._condition = threading.Condition()
        self._requested_mode: Screen | None = None
        self._request_pending = False
        self._shutdown_requested = False
        self._coordinator: threading.Thread | None = None
        self._active_mode: Screen | None = None
        self._active_service: CameraCaptureService | None = None
        self._worker: FrameWorker | None = None
        self._parking_return_mode = Screen.ROAD_FACING
        self._states = {mode: ModeState.OFF for mode in FEATURE_MODES}
        self._errors: dict[Screen, str | None] = {
            mode: None for mode in FEATURE_MODES
        }

    @property
    def selected_mode(self) -> Screen | None:
        with self._condition:
            return self._requested_mode

    @property
    def display_mode(self) -> Screen | None:
        with self._condition:
            if self._requested_mode is not None:
                return self._requested_mode
            return next(
                (
                    mode
                    for mode in FEATURE_MODES
                    if self._states[mode] is ModeState.STOPPING
                ),
                None,
            )

    def select(self, mode: Screen | None) -> bool:
        if mode is Screen.HOME:
            mode = None
        if mode is not None and mode not in self._processor_factories:
            raise ValueError(f"Unsupported feature mode: {mode}")
        with self._condition:
            if self._shutdown_requested:
                raise RuntimeError("Cannot select a mode after runtime shutdown")
            if any(
                self._states[item] in (ModeState.STARTING, ModeState.STOPPING)
                for item in FEATURE_MODES
            ):
                return False
            current = self._requested_mode
            if mode is current:
                return False
            if mode is not None and any(
                self._states[item] is ModeState.ERROR for item in FEATURE_MODES
            ):
                return False

            if current is Screen.ROAD_FACING and mode is Screen.PARKING:
                self._parking_return_mode = Screen.ROAD_FACING
            elif current is None and mode is Screen.PARKING:
                self._parking_return_mode = Screen.ROAD_FACING

            if current is not None:
                self._transition_state(current, ModeState.STOPPING)
            if mode is not None:
                self._errors[mode] = None
                self._transition_state(mode, ModeState.STARTING)
            self._requested_mode = mode
            self._request_pending = True
            self._ensure_coordinator()
            self._condition.notify_all()
            return True

    def toggle_mode(self, mode: Screen) -> bool:
        with self._condition:
            current = self._requested_mode
            if any(
                self._states[item] in (ModeState.STARTING, ModeState.STOPPING)
                for item in FEATURE_MODES
            ):
                return False
        if mode is Screen.PARKING:
            return self.toggle_parking()
        return self.select(None if current is mode else mode)

    def toggle_parking(self) -> bool:
        with self._condition:
            current = self._requested_mode
            if any(
                self._states[item] in (ModeState.STARTING, ModeState.STOPPING)
                for item in FEATURE_MODES
            ):
                return False
            if current is Screen.PARKING:
                target = (
                    None
                    if self._states[Screen.PARKING] is ModeState.ERROR
                    else self._parking_return_mode
                )
            else:
                target = Screen.PARKING
        return self.select(target)

    def exit_parking(self) -> bool:
        with self._condition:
            if self._requested_mode is not Screen.PARKING:
                return False
            target = self._parking_return_mode
        return self.select(target)

    def shutdown(self, timeout: float = 20.0) -> None:
        with self._condition:
            if self._coordinator is None:
                return
            if self._requested_mode is not None:
                current = self._requested_mode
                if self._states[current] is not ModeState.STOPPING:
                    self._transition_state(current, ModeState.STOPPING)
            self._shutdown_requested = True
            self._request_pending = True
            self._requested_mode = None
            self._condition.notify_all()
            coordinator = self._coordinator
        coordinator.join(timeout)
        if coordinator.is_alive():
            raise TimeoutError("Mode coordinator did not finish shutting down")
        with self._condition:
            if self._worker is not None or self._active_service is not None:
                reason = "camera or worker is still active"
                raise RuntimeError(f"Runtime shutdown incomplete: {reason}")

    def snapshot(self, mode: Screen) -> ModeSnapshot:
        with self._condition:
            state = self._states[mode]
            service = self._active_service if self._active_mode is mode else None
            worker = self._worker if self._active_mode is mode else None
            error = self._errors[mode]

            if state is ModeState.STARTING and service is not None and worker is not None:
                if (
                    service.status is CaptureStatus.RUNNING
                    and worker.status is WorkerStatus.RUNNING
                ):
                    self._transition_state(mode, ModeState.RUNNING)
                    state = ModeState.RUNNING
            if worker is not None and worker.error:
                error = worker.error
                if state in (ModeState.STARTING, ModeState.RUNNING):
                    self._errors[mode] = error
                    self._transition_state(mode, ModeState.ERROR)
                    state = ModeState.ERROR
            elif (
                service is not None
                and service.status is CaptureStatus.ERROR
                and state in (ModeState.STARTING, ModeState.RUNNING)
            ):
                error = service.error or "Camera capture failed"
                self._errors[mode] = error
                self._transition_state(mode, ModeState.ERROR)
                state = ModeState.ERROR
            if service is not None and service.error:
                error = service.error
                if state in (ModeState.STARTING, ModeState.RUNNING):
                    self._errors[mode] = error
                    self._transition_state(mode, ModeState.ERROR)
                    state = ModeState.ERROR

            if worker is not None and worker.status is WorkerStatus.RUNNING:
                model_state = ModelState.READY
            elif worker is not None and worker.status is WorkerStatus.ERROR:
                model_state = (
                    ModelState.UNAVAILABLE
                    if worker.error_type == "FileNotFoundError"
                    else ModelState.ERROR
                )
            elif service is not None and service.status is CaptureStatus.RUNNING:
                model_state = ModelState.LOADING
            elif state is ModeState.OFF:
                model_state = ModelState.OFF
            else:
                model_state = ModelState.OFF

            camera_state = (
                service.status.value.upper() if service is not None else "OFF"
            )
            return ModeSnapshot(
                mode=mode,
                mode_state=state,
                camera_state=camera_state,
                model_state=model_state,
                capture_fps=(
                    service.capture_fps
                    if service and state is ModeState.RUNNING
                    else None
                ),
                inference_ms=(
                    worker.inference_ms
                    if worker and state is ModeState.RUNNING
                    else None
                ),
                inference_fps=(
                    worker.inference_fps
                    if worker and state is ModeState.RUNNING
                    else None
                ),
                error=error,
            )

    def status(self, mode: Screen) -> str:
        snapshot = self.snapshot(mode)
        fields = [
            f"Mode: {snapshot.mode_state.value}",
            f"Camera: {snapshot.camera_state}",
            f"Model: {snapshot.model_state.value}",
        ]
        if snapshot.capture_fps is not None:
            fields.append(f"Capture: {snapshot.capture_fps:.1f} FPS")
        if snapshot.inference_ms is not None:
            fields.append(f"Inference: {snapshot.inference_ms:.0f} ms")
        if snapshot.inference_fps is not None:
            fields.append(f"Inference rate: {snapshot.inference_fps:.1f} FPS")
        if snapshot.error:
            fields.append(f"Error: {snapshot.error}")
        return " | ".join(fields)

    def latest_frame(self, mode: Screen):
        with self._condition:
            if self._active_mode is not mode or self._requested_mode != mode:
                return None
            worker = self._worker
            service = self._active_service
            state = self._states[mode]
        if state is ModeState.ERROR:
            return None
        if worker is not None and worker.error:
            return None
        if service is not None and service.error:
            return None
        if worker is not None:
            result = worker.results.latest()
            if result is not None:
                return result
        if service is not None:
            return service.frames.latest()
        return None

    def _transition_state(self, mode: Screen, new_state: ModeState) -> None:
        current = self._states[mode]
        if new_state not in VALID_TRANSITIONS[current]:
            raise RuntimeError(
                f"Invalid {mode.value} state transition: "
                f"{current.value} -> {new_state.value}"
            )
        self._states[mode] = new_state

    def _ensure_coordinator(self) -> None:
        if self._coordinator is None:
            self._coordinator = threading.Thread(
                target=self._coordinate,
                name="mode-coordinator",
                daemon=True,
            )
            self._coordinator.start()

    def _service_for_mode(self, mode: Screen) -> CameraCaptureService:
        role = {
            Screen.ROAD_FACING: CameraRole.ROAD_FACING_CSI,
            Screen.DRIVE_FACING: CameraRole.DRIVE_FACING_USB,
            Screen.PARKING: CameraRole.PARKING_CSI,
        }[mode]
        return self._camera_services.for_role(role)

    def _coordinate(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._request_pending or self._shutdown_requested
                )
                target = self._requested_mode
                self._request_pending = False
                shutting_down = self._shutdown_requested
            try:
                self._transition(target)
            except Exception as exc:
                logger.exception("Mode transition failed")
                with self._condition:
                    mode = target or self._active_mode
                    if mode is not None:
                        self._errors[mode] = str(exc)
                        if self._states[mode] is not ModeState.ERROR:
                            self._transition_state(mode, ModeState.ERROR)
                        self._requested_mode = mode
            if shutting_down:
                return

    def _transition(self, target: Screen | None) -> None:
        with self._condition:
            old_mode = self._active_mode
            old_service = self._active_service
            old_worker = self._worker
        new_service = self._service_for_mode(target) if target is not None else None

        if old_worker is not None:
            old_worker.stop()
            with self._condition:
                self._worker = None
        if old_service is not None and old_service is not new_service:
            old_service.stop()
            with self._condition:
                self._active_service = None
        if old_mode is not None and old_mode is not target:
            with self._condition:
                if self._states[old_mode] is ModeState.STOPPING:
                    self._transition_state(old_mode, ModeState.OFF)
        if target is None:
            if old_service is not None and old_service is new_service:
                old_service.stop()
            with self._condition:
                self._active_mode = None
                self._active_service = None
                if old_mode is not None and self._states[old_mode] is ModeState.STOPPING:
                    self._transition_state(old_mode, ModeState.OFF)
            return

        factory = self._processor_factories[target]
        worker = FrameWorker(
            target.value,
            new_service.frames,
            lambda: factory(self._project_root),
        )
        with self._condition:
            self._active_mode = target
            self._active_service = new_service
            self._worker = None
        if new_service is not old_service:
            new_service.start()
        with self._condition:
            self._worker = worker
        worker.start()
