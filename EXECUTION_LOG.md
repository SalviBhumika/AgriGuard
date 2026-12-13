# Execution log

## 13 December 2026
- Connected GitHub repository confirmed; repository was empty at first inspection.
- Added README, dataset protocol, experimental protocol, label harmonisation, manifest loaders, segmentation model builder, epoch trainer, metrics, evaluator, API, ONNX export, MC-dropout uncertainty, spraying simulation, coordinate mapping, ablation runner, test workflow and configs.
- Training code logs train/validation pixel accuracy, loss, mIoU, weed IoU/F1/precision/recall, learning rate and epoch duration.
- Trainer saves per-epoch CSV history, accuracy/loss/score/LR curves, confusion matrix, best checkpoint and config.
- Container environment: PyTorch 2.10.0 CPU-only, no NVIDIA GPU; available memory approximately 4.7 GB. External DNS/network download from container is unavailable.
- No PhenoBench, Sorghum or EWIS1 data was downloaded or trained in this runtime. No real agricultural benchmark scores are claimed.
- Earlier CPU synthetic smoke test exercised five epochs with TinyUNet; it generated a checkpoint, CSV and plots but is not a dataset result.
- Dataset licences and source IDs documented. WeedMap is excluded from commercial reuse without permission.
