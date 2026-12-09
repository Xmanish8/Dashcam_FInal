# Camera setup

## Road-facing CSI camera

The integrated prototype creates one `Picamera2` instance for its road-facing
CSI camera. It requests a 640×480 `RGB888` stream at 25 FPS by default. Camera
configuration must be tested on the target Raspberry Pi OS/libcamera stack;
these settings are requests, not a hardware compatibility guarantee.

Do not launch a standalone CSI-camera diagnostic at the same time as the
integrated app. The standalone traffic and parking tools create their own camera
instances and are not coordinated with the app.

## Driver-facing USB camera

The integrated prototype uses OpenCV V4L2 capture for the driver-facing USB
camera. Its default device is `/dev/video0`; override it with
`--driver-device /dev/videoN` if needed. The standalone drowsiness prototype
uses a camera-index argument and may have a different index convention. Verify
the actual UVC node on the Pi rather than assuming both scripts select the same
physical camera.

The USB camera must be positioned to see the driver's face. The current drowsy
state is based on face-mesh eye landmarks and an EAR threshold, not a validated
driver-monitoring safety system.

## Camera ownership and color

Only one process should own a given camera. The parking standalone script
defaults to CSI and is not integrated into the main application's capture path.
Sharing the CSI frames and switching modes safely are future integration work.

The integrated app requests `RGB888` and forwards the captured frame to OpenCV
processing; confirm channel order on the target Pi with a color target before
relying on the overlays or detector accuracy.
