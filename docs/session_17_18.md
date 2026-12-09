# VisionPort — Sessions 17 & 18

The previous YOLO gateway and synthetic COCO audit remain unchanged.
The new PyTorch pipeline needs the actual classroom IDD ZIP with Pascal VOC XML,
not the existing synthetic JSON samples.

## Local GPU / PyCharm terminal

Use the existing environment with compatible CUDA PyTorch and torchvision.
Run from the project root:

```powershell
python -m train.train --zip "idd-detection.zip" --audit-only
python -m train.train --device cuda --batch-size 1 --min-size 480 --max-size 800
```

Inspect runs/idd/ground_truth.png before training; use --zero-based for both
commands only if your annotation convention requires it. The default is the
classroom VOC conversion. Default training parameters: three epochs, batch
size 2, SGD lr 0.005, momentum 0.9, weight decay 0.0005. The example above
reduces image size and batch size for lower-VRAM GPUs.

To continue training use the same flags and add
--resume runs/idd/fasterrcnn_idd_checkpoint.pth. --epochs means additional
epochs when resuming. Keep the same dataset and class mapping.

## Google Colab

Enable a GPU runtime, clone the repository, change to its root directory,
upload the ZIP, and run the same module with --zip /content/idd-detection.zip.
Download the checkpoint before the runtime resets.

## Evidence

- audit.json and ground_truth.png: file counts, pair matching, classes, boxes.
- Console: CUDA device, split, batch shapes, four detection loss components.
- history.json and training_loss.png: actual epoch losses and times.
- validation_prediction.png and validation_predictions.json: actual inference.
- fasterrcnn_idd_checkpoint.pth: model, SGD state, labels and history.

The seeded 80/20 random split is a classroom exercise, not sequence-separated
evaluation. No mAP or accuracy claim is made. Training requires the real dataset
and pretrained weights (or --no-pretrained for an offline smoke test).
