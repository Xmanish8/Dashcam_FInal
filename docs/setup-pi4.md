# Raspberry Pi 4 setup

This document covers the current integrated prototype, not a production
deployment. Camera lifecycle and selected frame workers exist, but the
application has not been hardware-tested or benchmarked on the target Pi.

## Runtime prerequisites

Use a Raspberry Pi OS image with the matching Picamera2/libcamera stack. The
integrated GUI/camera path uses OpenCV, NumPy, Picamera2 and ONNX Runtime
for Road traffic-light inference. Parking additionally needs PyTorch/Ultralytics.
The standalone feature tools may require NCNN and EasyOCR. The repository does
not yet provide one complete, Pi-validated dependency lock or installation
manifest. Resolve compatible versions for the chosen Pi OS and Python before
deployment; do not install a desktop OpenCV wheel that conflicts with the
system camera stack.

The DMS backend requirements are listed in
`src/dashcam/features/driver/drowsiness/face_mesh_onnx/requirements.txt`, but
they do not describe the complete application dependency set.

## Model files

The integrated road models are expected at:

```text
assets/models/traffic_lights/best.onnx
```

Road traffic-light inference currently uses the ONNX file. The segmentation
assets are retained but are not connected to the integrated frame worker. The
existing DMS prototype expects two ONNX files under `assets/models/drowsiness/`;
they are currently missing. See `docs/model-assets.md`. Parking weights are
retained and load only when Parking is selected. Number-plate assets remain
deferred.

## Launch the GUI

From the repository root:

```bash
PYTHONPATH=src QT_QPA_PLATFORM=xcb python3 -m dashcam.app
```

Choose Road Facing, Drive Facing, or Parking by clicking a mode button, or use
`1`, `2`, or `P`. Re-select the active mode or press `Esc` to stop it; `Q`
exits. Pressing `P` while Parking is active returns to Road Facing. Selecting a
mode starts its capture service and frame worker. Number-plate detection/OCR is
not imported or initialized by the integrated app. No camera or inference
behavior has been validated on the target hardware.

The prior integrated inference prototype is retained as
`tools/standalone/adas_integrated_prototype.py` for reference; it is not the
current app entry point.

## Standalone parking reference

The independent parking GUI can still be started for diagnostics with:

```bash
PYTHONPATH=src python3 -m dashcam.features.parking.parking_live_gui --camera csi
```

It opens its own camera and loads the parking model. This separate tool is not
connected to the GUI shell. Do not run it alongside another CSI-camera owner.
