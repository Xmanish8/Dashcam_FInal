# Camera setup

## CSI capture service

The app constructs one CSI capture service. Road Facing and Parking both map to
that same service, which owns its single `Picamera2` session and publishes only
the latest frame. Switching between those modes stops the old feature worker
but does not create another CSI camera owner. CSI access begins only after a
mode is selected.

The service requests 640x480 `RGB888`; existing Picamera2/OpenCV code in this
repository treats these arrays as BGR ordered. Verify this format and color
interpretation on the target Raspberry Pi OS/libcamera stack.

Do not launch standalone CSI diagnostics (including the old parking GUI) while
the integrated app is using the CSI camera. Those tools still create their own
camera sessions and are not coordinated with the app.

## USB capture service

Drive Facing uses the single OpenCV V4L2 service, currently configured for
camera index 0 (`/dev/video1`), 640x480 MJPG, and a one-frame capture buffer.
Verify that this index matches the intended UVC camera on the Pi. The service
owns the handle until the mode is stopped.

The current drowsiness models are absent, so the mode reports the required
paths and does not run inference. The retained standalone DMS code uses face
landmarks and an EAR threshold; it is not a validated driver-monitoring safety
system.

## Worker ownership

Capture is performed by camera service threads; feature processing is performed
by a separate worker thread; OpenCV display and mode switching stay in the GUI
thread. Each worker reads the latest-frame slot, so old frames are replaced
rather than queued. A mode transition stops the prior feature worker before
starting another mode. If shutdown times out, the runtime refuses to start
another owner for that camera and reports the failure.

The GUI polls thread-safe runtime snapshots to render OFF, STARTING, RUNNING,
STOPPING, and ERROR states separately from camera and model states. Capture
rate and feature-worker timing are shown only after a real measurement is
available. OpenCV HighGUI has no text-entry widget in this interface, so `P`
is handled as a mode shortcut.
