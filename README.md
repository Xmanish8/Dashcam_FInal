# Raspberry Pi 4 ADAS Dashcam

This repository contains prototype software and model assets for a Raspberry Pi 4
dashcam. The current integrated runner combines road-facing segmentation and
traffic-light detection with a separate USB-camera drowsiness worker. It is not
production-ready and has not been validated on the target Pi in this restructuring
task.

## Current layout

- `src/dashcam/app.py` — current integrated prototype.
- `src/dashcam/features/road/` — segmentation and traffic-light code.
- `src/dashcam/features/driver/drowsiness/` — DMS prototype and ONNX backend.
- `src/dashcam/features/parking/parking_live_gui.py` — preserved standalone
  parking GUI; it currently owns its own camera and is not integrated into the
  app.
- `assets/models/` — preserved model exports and weights, including required
  parking weights.
- `features_later/number_plate/` — complete number-plate source and assets,
  intentionally not imported or started by the integrated runner.
- `tools/standalone/` and `experiments/notebooks/` — diagnostic scripts and
  notebooks.
- `archive/legacy/` — prior pipeline and its checkpoints.
- `docs/` — setup, camera, model-asset, and troubleshooting notes.

## Run the integrated prototype

On the Raspberry Pi, from the repository root, with the needed Python packages
and model assets already available:

```bash
PYTHONPATH=src QT_QPA_PLATFORM=xcb python3 -m dashcam.app
```

The existing preview supports `Q`/`Esc` to quit and `S` to save a screenshot.
The runner does not yet provide the requested three-control GUI or Parking
activation with `P`. Parking remains a standalone diagnostic application until
camera ownership and mode behavior are designed.

See [docs/setup-pi4.md](docs/setup-pi4.md), [docs/camera-setup.md](docs/camera-setup.md),
[docs/model-assets.md](docs/model-assets.md), and
[docs/troubleshooting.md](docs/troubleshooting.md) before deployment.

## Project scope

The first integrated application excludes number-plate detection/OCR. Its
complete package and weights are preserved under `features_later/number_plate/`
for later work. Parking source and weights remain in the repository under
`src/dashcam/features/parking/` and `assets/models/parking/`.
