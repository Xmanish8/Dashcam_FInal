# Model assets

Model files are preserved in the repository. Do not remove or add ignore rules
for the parking or number-plate model assets.

| Feature | Repository asset | Format / approximate size | Runtime |
|---|---|---:|---|
| Lane/vehicle segmentation | `assets/models/segmentation/ncnn/model.ncnn.param` and `model.ncnn.bin` | NCNN; about 0.02 and 10.84 MiB | Native NCNN CPU backend |
| Segmentation alternatives | `assets/models/segmentation/onnx/best.onnx`, `assets/models/segmentation/source/best.pt`, and `assets/models/segmentation/source/best/` | ONNX about 11.46 MiB; PT about 5.20 MiB; extracted checkpoint tree about 5.66 MiB | Reference/alternative exports; not the integrated app's selected model |
| Traffic lights | `assets/models/traffic_lights/best.onnx` | ONNX about 9.99 MiB | ONNX Runtime CPU |
| Traffic alternatives | `assets/models/traffic_lights/best.pt`, `best.torchscript`, `ncnn/`, and `weights/yolo26n.pt` | PT about 5.22 MiB; TorchScript about 10.28 MiB; NCNN about 9.90 MiB; extra PT about 5.29 MiB | Retained; not all are used by the app |
| Parking | `assets/models/parking/yolov8n.pt` | PyTorch about 6.25 MiB | Ultralytics CPU; loaded lazily in Parking mode |
| Number plate | `features_later/number_plate/weights/numberplate_best.pt` | PyTorch about 5.97 MiB | Ultralytics/PyTorch + EasyOCR; excluded from first integrated app |
| Drowsiness | `assets/models/drowsiness/` | Required files are absent | DMS cannot initialize until supplied |

The two missing DMS files expected by the code are:

- `assets/models/drowsiness/face_detection_short_range.onnx`
- `assets/models/drowsiness/face_mesh_Nx3x192x192.onnx`

No replacement weights have been generated or downloaded. Obtain matching,
licensed model files before enabling DMS. The model metadata should be checked
for provenance and license before redistribution; for example, the
segmentation NCNN metadata identifies AGPL-3.0 and includes a machine-local
training path.

The root `best.pt` and extracted `source/best/` tree are near-identical archive
representations, but are both retained. Other similarly named exports are
preserved and must not be treated as interchangeable without checking their
metadata and intended runtime.
