# AgriGuard benchmark records

## PhenoBench validation — seed 42

The JSON file in this folder records the measured U-Net/ResNet34 validation metrics supplied from the Colab evaluation run.

**Important interpretation**
- This is PhenoBench validation performance, not an independent held-out test result.
- `best.pt` was selected using validation weed F1, so the validation set participated in model selection.
- The reported 33.04 FPS is model forward-pass inference on a Tesla T4 at batch size 1. It excludes image loading, preprocessing, camera transfer and spraying/actuation.
- Ignored partial-plant pixels (mask ID 255) are excluded from the confusion matrix and metrics.
- The values are a record of the supplied run. Re-run the evaluation with the archived checkpoint and exact manifest to independently reproduce them.

Do not merge this score with later ONNX, CPU or Jetson benchmarks. Keep each model/runtime/device/configuration as a separate record.
