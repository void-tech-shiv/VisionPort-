# VisionPort

A GPU-trained, GPU-served vision system for Indian traffic.

## Current version

v0.1 - pretrained YOLOv8n demo, FastAPI gateway, request trace

## Codebase tour

| Part | Location | Will contain |
|---|---|---|
| Data pipeline | `data/`, `train/dataset.py` | Dataset loading and preprocessing for training |
| Training loop | `train/train.py` | Model training and optimisation loop |
| Architecture file | `train/model.py` | Model architecture and configuration |
| Evaluation harness | `eval/` | Model evaluation and performance metrics |
| Optimisation script | `optimise/` | Model optimisation for efficient inference |
| Triton config | `serve/triton/` | NVIDIA Triton model-serving configuration |

## Environment

See `env_report.md`. Recreate with:

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

## How to run

```powershell
uvicorn serve.gateway_trace:app --reload
```

Then open `http://127.0.0.1:8000/docs` in your browser.

## Known limitations

- Pretrained on COCO, not on Indian traffic.
- No auto-rickshaw class.

## Sessions 17–18 — IDD Faster R-CNN training

New training pipeline: real IDD Pascal VOC XML matching, PyTorch Dataset and DataLoader, Faster R-CNN ResNet-50 FPN, SGD momentum, Autograd, validation visualisation and checkpointing. Existing YOLO gateway remains available.

See [Session 17–18 instructions](docs/session_17_18.md). The real IDD dataset is required; existing synthetic COCO images are not a substitute.

Run dataset tests: `python -m unittest discover -s tests -v`.

## Sessions 6–14 — YOLO model artefact lifecycle

[Classroom instructions](docs/artefact_lifecycle.md): audit, checkpoint inspection, ONNX export/validation, TensorRT FP32/FP16 builder, INT8 calibration and held-out precision comparison. Source implemented; GPU results must be generated on the target device with real data.
