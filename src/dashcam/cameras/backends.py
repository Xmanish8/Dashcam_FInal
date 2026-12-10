"""Lazy Picamera2 and V4L2 backends used only by capture-service threads."""

from __future__ import annotations

import threading

import cv2
import numpy as np


class Picamera2Session:
    def __init__(self, width: int = 640, height: int = 480) -> None:
        self._width = width
        self._height = height
        self._camera = None
        self._lock = threading.Lock()

    def start(self) -> None:
        from picamera2 import Picamera2

        camera = Picamera2()
        try:
            config = camera.create_preview_configuration(
                main={"size": (self._width, self._height), "format": "RGB888"},
                buffer_count=3,
            )
            camera.configure(config)
            camera.start()
        except Exception:
            camera.close()
            raise
        with self._lock:
            self._camera = camera

    def read(self) -> np.ndarray | None:
        with self._lock:
            camera = self._camera
        if camera is None:
            return None
        return camera.capture_array()

    def stop(self) -> None:
        with self._lock:
            camera = self._camera
            self._camera = None
        if camera is not None:
            try:
                camera.stop()
            finally:
                camera.close()


class OpenCVCameraSession:
    def __init__(
        self,
        device: int = 1,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self._device = device
        self._width = width
        self._height = height
        self._capture: cv2.VideoCapture | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        capture = cv2.VideoCapture(self._device, cv2.CAP_V4L2)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"USB camera /dev/video{self._device} cannot open")
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        capture.set(cv2.CAP_PROP_FPS, 25)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        with self._lock:
            self._capture = capture

    def read(self) -> np.ndarray | None:
        with self._lock:
            capture = self._capture
        if capture is None:
            return None
        ok, frame = capture.read()
        return frame if ok else None

    def stop(self) -> None:
        with self._lock:
            capture = self._capture
            self._capture = None
        if capture is not None:
            capture.release()


def create_default_camera_services() -> "CameraServices":
    """Build two unopened service objects; no hardware is touched here."""
    from .capture import CameraCaptureService, CameraServices

    return CameraServices(
        csi=CameraCaptureService("csi", Picamera2Session),
        usb=CameraCaptureService("usb", OpenCVCameraSession),
    )
