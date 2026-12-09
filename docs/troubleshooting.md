# Troubleshooting

## App exits because a model is missing

Check `docs/model-assets.md`. The expected DMS ONNX weights are not present in
this repository. Road-model loading errors are reported by the prototype, but
actual startup behavior still needs validation on a Pi with the selected model
files and runtimes.

## Picamera2 cannot initialize

Run the app only on the configured Raspberry Pi camera stack and confirm that
no other process owns the CSI camera. Do not use the standalone parking or
traffic camera programs concurrently with the integrated runner.

## USB driver camera cannot open

Check the physical camera and its V4L2 device node, then pass the correct node
using `--driver-device /dev/videoN`. Device numbering can change between boots
or when USB devices are added.

## GUI is unavailable

The current integrated prototype uses OpenCV display windows. In a desktop
session, use the display environment supported by that Pi OS image. Without a
desktop display, the app selects headless mode; it does not provide the planned
button-based GUI in headless mode.

## Slow inference or high temperature

The Raspberry Pi 4 is CPU- and thermally constrained. The integrated prototype
uses a sequential road-model worker, but the DMS worker can run at the same
time. Reduce requested inference frequency only after measuring the target
hardware, and monitor temperature and throttling. No performance guarantee is
made here.

## Parking is not available in the integrated app

This is expected in the current restructuring. The parking implementation is
preserved as a standalone tool at
`src/dashcam/features/parking/parking_live_gui.py`; its weights are at
`assets/models/parking/yolov8n.pt`. The planned GUI button/`P` activation and
shared CSI-camera behavior are not implemented.
