# Troubleshooting

## Camera view is unavailable

Select a mode to request camera startup. The status panel separates mode state
from camera and model state and reports camera-open/capture errors. Check the Pi
CSI/libcamera configuration for Road Facing/Parking, and confirm the configured
USB camera index for Drive Facing. A failed mode can be reset by selecting its
active button to stop it, then selecting it again.

## GUI is unavailable

The shell uses OpenCV HighGUI. Launch it in a graphical desktop session with a
working display backend. It has no headless mode.

## Feature worker reports an error

Worker initialization and inference errors are reported in the status panel and
logged. Drive Facing cannot initialize until both ONNX assets listed in
`docs/model-assets.md` are supplied. Road Facing currently connects only the
traffic-light detector; lane/vehicle segmentation is not connected. Metrics are
shown only after the runtime has measurements; unavailable values are not
replaced with estimates.

## Parking is unavailable or exits

Parking requires the existing Ultralytics runtime and
`assets/models/parking/yolov8n.pt`. It is loaded only after selecting Parking
or pressing `P`; exiting returns to Road Facing and releases the worker's model
reference. Do not run `src/dashcam/features/parking/parking_live_gui.py` beside
the app because that standalone script opens its own CSI camera.

## Slow inference or high temperature

The worker processes the newest available frame and skips superseded frames,
but no performance testing has been done on Raspberry Pi hardware. Do not infer
real-time performance or safety suitability from desktop/static checks.
