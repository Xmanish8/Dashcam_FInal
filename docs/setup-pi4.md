# Raspberry Pi 4 setup

This document covers the current integrated prototype, not a production
deployment. It uses CPU-oriented model backends and has not been benchmarked or
validated on the target hardware as part of this restructuring.

## Runtime prerequisites

Use a Raspberry Pi OS image with the matching Picamera2/libcamera stack. The
project imports OpenCV, NumPy, Picamera2, NCNN, ONNX Runtime, and (for the
standalone parking and number-plate tools) PyTorch/Ultralytics. Number-plate
support additionally uses EasyOCR. The repository does not yet provide one
complete, Pi-validated dependency lock or installation manifest. Resolve
compatible versions for the chosen Pi OS and Python before deployment; do not
install a desktop OpenCV wheel that conflicts with the system camera stack.

The DMS backend requirements are listed in
`src/dashcam/features/driver/drowsiness/face_mesh_onnx/requirements.txt`, but
they do not describe the complete application dependency set.

## Model files

The integrated road models are expected at:

```text
assets/models/segmentation/ncnn/model.ncnn.param
assets/models/segmentation/ncnn/model.ncnn.bin
assets/models/traffic_lights/best.onnx
```

The integrated app also expects two DMS ONNX files under
`assets/models/drowsiness/`; they are currently missing. See
`docs/model-assets.md`. Parking and number-plate models are retained separately.

## Launch the current integrated prototype

From the repository root:

```bash
PYTHONPATH=src QT_QPA_PLATFORM=xcb python3 -m dashcam.app
```

`--no-dms`, `--no-seg`, and `--no-traffic` disable their respective model
branches. `--driver-device /dev/videoN` selects another USB V4L2 node.
`--headless` disables the OpenCV preview. `Q`/`Esc` quits and `S` saves a
screenshot.

The app currently provides an OpenCV preview, not the planned three-button
GUI. Parking remains a separate standalone program; there is no button or `P`
key activation in this runner. Number-plate detection/OCR is not imported or
initialized by the app.

## Standalone parking reference

The independent parking GUI can be started for diagnostics with:

```bash
PYTHONPATH=src python3 -m dashcam.features.parking.parking_live_gui --camera csi
```

It opens its own camera, loads the parking model, and exits with `Q`. Do not
run it alongside the integrated app on the same CSI camera.
