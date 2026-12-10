# Raspberry Pi 4 ADAS Dashcam

This repository contains prototype software and model assets for a Raspberry Pi 4
dashcam. The integrated entry point has Road Facing, Drive Facing, and Parking
modes, with camera capture services and background frame workers. Feature
coverage is partial: segmentation is not connected, DMS weights are missing,
and hardware behavior has not been validated.

## Current layout

- `src/dashcam/app.py` — GUI entry point.
- `src/dashcam/gui/` — OpenCV-based mode selection and display; UI callbacks do
  not perform capture or inference.
- `src/dashcam/cameras/` — one shared CSI capture service, one USB capture
  service, Picamera2/V4L2 backends, and a bounded latest-frame handoff.
- `src/dashcam/workers/` — frame workers and frame-based feature adapters.
- `src/dashcam/runtime.py` — asynchronous mode lifecycle coordination.
- `src/dashcam/features/road/` — segmentation and traffic-light code.
- `src/dashcam/features/driver/drowsiness/` — DMS prototype and ONNX backend.
- `src/dashcam/features/parking/parking_live_gui.py` — preserved parking
  implementation; its camera-opening `main()` remains standalone. The app
  lazily loads the same parking weights in a worker using the shared CSI
  service. The separate integrated inference prototype is preserved at
  `tools/standalone/adas_integrated_prototype.py`.
- `assets/models/` — preserved model exports and weights, including required
  parking weights.
- `features_later/number_plate/` — complete number-plate source and assets,
  intentionally not imported or started by the integrated runner.
- `tools/standalone/` and `experiments/notebooks/` — diagnostic scripts and
  notebooks.
- `archive/legacy/` — prior pipeline and its checkpoints.
- `docs/` — setup, camera, model-asset, and troubleshooting notes.

## Run the GUI

From the repository root, with the existing OpenCV and NumPy dependencies
available:

```bash
PYTHONPATH=src QT_QPA_PLATFORM=xcb python3 -m dashcam.app
```

The three buttons show each mode state and toggle the selected mode. `1` and
`2` select Road Facing and Drive Facing; `P` toggles Parking, which returns to
Road Facing when it exits. Events during a mode transition are ignored. The
status panel reports mode, camera, model, available capture/feature timing, and
errors. Capture and feature work start only after mode selection. Road Facing
connects the traffic-light detector but not segmentation. Drive Facing reports
the exact missing ONNX assets. Parking uses the shared CSI capture service and
loads its model only when selected. The GUI has no text-entry controls.

See [docs/setup-pi4.md](docs/setup-pi4.md), [docs/camera-setup.md](docs/camera-setup.md),
[docs/model-assets.md](docs/model-assets.md), and
[docs/troubleshooting.md](docs/troubleshooting.md) before deployment.

## Project scope

The first integrated application excludes number-plate detection/OCR. Its
complete package and weights are preserved under `features_later/number_plate/`
for later work and are not imported by the integrated application. Parking
source and weights remain in the repository under
`src/dashcam/features/parking/` and `assets/models/parking/`.
