# VisionPort — Sessions 6, 7, 11, 13 and INT8 PTQ

Session 6 already exists: make_audit_dataset.py, audit_dataset.py and explore_coco.py.
Its intentionally damaged synthetic dataset must NOT be used for model accuracy
or INT8 calibration. Sessions 17–18 Faster R-CNN remain separate from this
YOLOv8 export exercise. These commands implement the uploaded classroom
checkpoint -> ONNX -> TensorRT pipeline, not Faster R-CNN export.

## Setup

From the repository root in the existing CUDA-compatible Python environment:

    python -m pip install -r requirements-artefacts.txt

Install TensorRT 10.x for the CUDA version supported by the driver (for example
tensorrt-cu12>=10,<11 in a compatible CUDA 12 Colab environment). Do not replace
the working PyTorch installation blindly. The direct builder uses the Session
13 TensorRT 10 API; TensorRT 11 has a different precision configuration.

## Session 6 — Audit

    python make_audit_dataset.py
    python audit_dataset.py
    python explore_coco.py

## Session 7 and ONNX

    python inspect_artefacts.py
    python -m optimise.artefacts onnx
    python inspect_artefacts.py

Official yolov8n.pt downloads through Ultralytics if missing. Only load trusted
checkpoints. Inventory includes actual sizes, architecture layers, parameters,
checkpoint metadata, theoretical weight storage, graph operators and tensor
shapes. ONNX checker and a deterministic CPU ONNX Runtime vs PyTorch numerical
test verify the exported graph.

## TensorRT (Session 13)

    python -m optimise.artefacts build --workspace 2
    python inspect_artefacts.py

Builds separate FP32 (TF32 disabled) and FP16-enabled engines from the same
static ONNX. The .plan files are raw TensorRT bytes; .engine files include
Ultralytics metadata for prediction/validation. Engines are target-GPU and
TensorRT-version dependent. Rebuild on the deployment GPU. FP16 may still use
FP32 layers. File size is not a speed measurement.

## INT8 PTQ

Prepare real labelled COCO images and annotations from the classroom IDD archive.
Extract the archive locally or in Colab first. Supply an actual YOLO checkpoint
whose class names match the dataset. Use --alias pedestrian=person only if
appropriate. The notebook's six sequential IDs do not match COCO YOLOv8n's
80-class IDs; do not evaluate them against that checkpoint. In particular
autorickshaw is not a COCO class. A trained IDD YOLO checkpoint with that class
is required for a meaningful six-class evaluation; this pipeline rejects
unmapped and merged classes rather than fabricating accuracy.

    python -m optimise.calibration --annotations annotations.json --images idd_images --weights yolov8n.pt --alias pedestrian=person

If your data includes autorickshaw, replace yolov8n.pt with your compatible
IDD YOLO checkpoint for ALL stages (inspect, onnx, build, calibration, int8,
compare and package). Use a fresh --out directory for each checkpoint so
artefacts are never mixed. Use --output to choose a fresh calibration folder.

    python -m optimise.artefacts int8 --data runs/calibration/idd_int8.yaml
    python -m optimise.artefacts compare --data runs/calibration/idd_int8.yaml
    python -m optimise.artefacts package

The same seeded 80/20 calibration/test split is used for every precision.
Calibration uses val only; metrics use test only. For final real-world
evaluation split by driving sequence instead of random frames.
Comparison measures actual synchronized end-to-end prediction latency
(mean/median/P95), FPS, file sizes, mAP50, mAP50-95, precision and recall.
Raw GPU kernel timing is not claimed. Example screenshot numbers are not
copied as project results. Outputs: runs/artefacts/*.json, *.csv, prediction
images, engines, plans and visionport_artefacts.zip.

## Colab

Enable GPU, clone repository, change into project directory, install the
dependencies, mount Drive if needed, and run these same commands with
absolute paths to the checkpoint, annotations, image directory and --out.
Copy the final zip to Drive before runtime reset. The RTX 3050 laptop can
use --workspace 1 if memory is limited. GPU runtime and real IDD data are
required to verify compilation, calibration and accuracy.
