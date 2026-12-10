"""Single-owner camera capture services and bounded latest-frame handoff."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .interfaces import CameraFactory, CameraRole, CameraSession

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrameSnapshot:
    sequence: int
    captured_at: float
    frame: np.ndarray


class LatestFrameSlot:
    """Keep only the newest copied frame; consumers never share writable memory."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._snapshot: FrameSnapshot | None = None
        self._sequence = 0

    def publish(self, frame: np.ndarray, captured_at: float | None = None) -> None:
        snapshot_time = time.monotonic() if captured_at is None else captured_at
        with self._condition:
            self._sequence += 1
            self._snapshot = FrameSnapshot(
                self._sequence, snapshot_time, frame.copy()
            )
            self._condition.notify_all()

    def latest(self, after_sequence: int = 0) -> FrameSnapshot | None:
        with self._condition:
            snapshot = self._snapshot
            if snapshot is None or snapshot.sequence <= after_sequence:
                return None
            return FrameSnapshot(
                snapshot.sequence, snapshot.captured_at, snapshot.frame.copy()
            )

    def clear(self) -> None:
        with self._condition:
            self._snapshot = None

    def wait_for_new(
        self, after_sequence: int, timeout: float
    ) -> FrameSnapshot | None:
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self._snapshot is not None
                    and self._snapshot.sequence > after_sequence
                ),
                timeout=timeout,
            )
            snapshot = self._snapshot
            if snapshot is None or snapshot.sequence <= after_sequence:
                return None
            return FrameSnapshot(
                snapshot.sequence, snapshot.captured_at, snapshot.frame.copy()
            )


class CaptureStatus(Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    ERROR = "error"
    STOPPING = "stopping"


class CameraCaptureService:
    """Own one physical camera session and publish frames on a dedicated thread."""

    def __init__(
        self,
        name: str,
        factory: CameraFactory,
        startup_timeout: float = 5.0,
        stop_timeout: float = 5.0,
    ) -> None:
        self.name = name
        self.frames = LatestFrameSlot()
        self._factory = factory
        self._startup_timeout = startup_timeout
        self._stop_timeout = stop_timeout
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._session: CameraSession | None = None
        self._status = CaptureStatus.STOPPED
        self._error: str | None = None
        self._capture_fps: float | None = None

    @property
    def status(self) -> CaptureStatus:
        with self._lock:
            return self._status

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def capture_fps(self) -> float | None:
        with self._lock:
            return self._capture_fps

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                if self._status in (CaptureStatus.STARTING, CaptureStatus.RUNNING):
                    return
                raise RuntimeError(f"{self.name} camera thread is still stopping")
            self._stop_event.clear()
            self._ready_event.clear()
            self._error = None
            self._capture_fps = None
            self.frames.clear()
            self._status = CaptureStatus.STARTING
            self._thread = threading.Thread(
                target=self._capture_loop,
                name=f"{self.name}-capture",
                daemon=True,
            )
            thread = self._thread
            thread.start()

        if not self._ready_event.wait(self._startup_timeout):
            self.stop()
            raise TimeoutError(f"{self.name} camera did not start in time")
        if self.status is CaptureStatus.ERROR:
            raise RuntimeError(self.error or f"{self.name} camera failed to start")

    def stop(self) -> None:
        with self._lock:
            thread = self._thread
            session = self._session
            if thread is None:
                if self._error is None:
                    self._status = CaptureStatus.STOPPED
                return
            self._status = CaptureStatus.STOPPING
            self._stop_event.set()

        if session is not None:
            try:
                session.stop()
            except Exception:
                logger.exception("Error requesting %s camera stop", self.name)

        thread.join(self._stop_timeout)
        if thread.is_alive():
            raise TimeoutError(
                f"{self.name} camera thread did not stop; refusing another owner"
            )
        with self._lock:
            self._thread = None
            self._session = None
            if self._error is None:
                self._status = CaptureStatus.STOPPED

    def _capture_loop(self) -> None:
        session = None
        try:
            if self._stop_event.is_set():
                return
            session = self._factory()
            with self._lock:
                self._session = session
            session.start()
            with self._lock:
                self._status = CaptureStatus.RUNNING
            self._ready_event.set()
            interval_started = time.monotonic()
            frame_count = 0

            while not self._stop_event.is_set():
                frame = session.read()
                if frame is None or frame.size == 0:
                    if self._stop_event.is_set():
                        break
                    raise RuntimeError(f"{self.name} camera returned no frame")
                self.frames.publish(frame)
                frame_count += 1
                now = time.monotonic()
                if now - interval_started >= 1.0:
                    with self._lock:
                        self._capture_fps = frame_count / (now - interval_started)
                    frame_count = 0
                    interval_started = now
        except Exception as exc:
            if not self._stop_event.is_set():
                logger.exception("%s camera capture failed", self.name)
                with self._lock:
                    self._error = f"{type(exc).__name__}: {exc}"
                    self._status = CaptureStatus.ERROR
        finally:
            self._ready_event.set()
            if session is not None:
                try:
                    session.stop()
                except Exception as exc:
                    logger.exception("%s camera cleanup failed", self.name)
                    with self._lock:
                        if self._error is None:
                            self._error = f"Camera cleanup: {type(exc).__name__}: {exc}"
                            self._status = CaptureStatus.ERROR
            with self._lock:
                self._session = None
                if self._error is None:
                    self._status = CaptureStatus.STOPPED


class CameraServices:
    """Expose exactly one CSI owner and one USB owner to all feature modes."""

    def __init__(
        self,
        csi: CameraCaptureService,
        usb: CameraCaptureService,
    ) -> None:
        if csi is usb:
            raise ValueError("CSI and USB must have distinct capture services")
        self.csi = csi
        self.usb = usb

    def for_role(self, role: CameraRole) -> CameraCaptureService:
        if role in (CameraRole.ROAD_FACING_CSI, CameraRole.PARKING_CSI):
            return self.csi
        if role is CameraRole.DRIVE_FACING_USB:
            return self.usb
        raise ValueError(f"Unsupported camera role: {role}")
