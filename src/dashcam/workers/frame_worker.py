"""Latest-frame feature workers; processors are created and released off the GUI thread."""

from __future__ import annotations

import logging
import threading
import time
from enum import Enum
from typing import Callable, Protocol

import numpy as np

from ..cameras.capture import FrameSnapshot, LatestFrameSlot

logger = logging.getLogger(__name__)


class FrameProcessor(Protocol):
    def process(self, frame: np.ndarray) -> np.ndarray: ...

    def close(self) -> None: ...


class WorkerStatus(Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    ERROR = "error"
    STOPPING = "stopping"


class FrameWorker:
    """Consume only newer frames; slow processing automatically skips stale frames."""

    def __init__(
        self,
        name: str,
        frames: LatestFrameSlot,
        processor_factory: Callable[[], FrameProcessor],
        stop_timeout: float = 10.0,
    ) -> None:
        self.name = name
        self.frames = frames
        self.results = LatestFrameSlot()
        self._processor_factory = processor_factory
        self._stop_timeout = stop_timeout
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._status = WorkerStatus.STOPPED
        self._error: str | None = None
        self._error_type: str | None = None
        self._inference_ms: float | None = None
        self._inference_fps: float | None = None

    @property
    def status(self) -> WorkerStatus:
        with self._lock:
            return self._status

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def error_type(self) -> str | None:
        with self._lock:
            return self._error_type

    @property
    def inference_ms(self) -> float | None:
        with self._lock:
            return self._inference_ms

    @property
    def inference_fps(self) -> float | None:
        with self._lock:
            return self._inference_fps

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._error = None
            self._error_type = None
            self._inference_ms = None
            self._inference_fps = None
            self._status = WorkerStatus.STARTING
            self._thread = threading.Thread(
                target=self._run,
                name=f"{self.name}-worker",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            thread = self._thread
            if thread is None:
                self._status = WorkerStatus.STOPPED
                return
            self._status = WorkerStatus.STOPPING
            self._stop_event.set()

        thread.join(self._stop_timeout)
        if thread.is_alive():
            raise TimeoutError(
                f"{self.name} worker did not stop; refusing to start another mode"
            )
        with self._lock:
            self._thread = None
            if self._error is None:
                self._status = WorkerStatus.STOPPED

    def _run(self) -> None:
        processor: FrameProcessor | None = None
        sequence = 0
        inference_count = 0
        rate_started = time.monotonic()
        try:
            processor = self._processor_factory()
            with self._lock:
                self._status = WorkerStatus.RUNNING
            while not self._stop_event.is_set():
                snapshot: FrameSnapshot | None = self.frames.wait_for_new(
                    sequence, timeout=0.1
                )
                if snapshot is None:
                    continue
                sequence = snapshot.sequence
                started = time.perf_counter()
                output = processor.process(snapshot.frame)
                elapsed = time.perf_counter() - started
                self.results.publish(output, snapshot.captured_at)
                inference_count += 1
                now = time.monotonic()
                with self._lock:
                    self._inference_ms = elapsed * 1000.0
                    if now - rate_started >= 1.0:
                        self._inference_fps = inference_count / (now - rate_started)
                        inference_count = 0
                        rate_started = now
        except Exception as exc:
            logger.exception("%s feature worker failed", self.name)
            with self._lock:
                self._error = str(exc)
                self._error_type = type(exc).__name__
                self._status = WorkerStatus.ERROR
        finally:
            if processor is not None:
                try:
                    processor.close()
                except Exception as exc:
                    logger.exception("%s processor cleanup failed", self.name)
                    with self._lock:
                        if self._error is None:
                            self._error = f"Cleanup: {type(exc).__name__}: {exc}"
                            self._error_type = type(exc).__name__
                            self._status = WorkerStatus.ERROR
            with self._lock:
                if self._error is None:
                    self._status = WorkerStatus.STOPPED
