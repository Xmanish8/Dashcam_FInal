"""Contracts for physical camera sessions and their owning capture services."""

from enum import Enum
from typing import Protocol

import numpy as np

CameraFrame = np.ndarray


class CameraRole(Enum):
    ROAD_FACING_CSI = "road-facing-csi"
    DRIVE_FACING_USB = "drive-facing-usb"
    PARKING_CSI = "parking-csi"


class CameraSession(Protocol):
    def start(self) -> None: ...

    def read(self) -> CameraFrame | None: ...

    def stop(self) -> None: ...


class CameraFactory(Protocol):
    def __call__(self) -> CameraSession: ...
