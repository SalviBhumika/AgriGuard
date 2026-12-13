# AgriGuard experimental protocol

Primary question: can segmentation maintain weed recall and crop safety across real agricultural imaging conditions?

Primary dataset: PhenoBench v1.1.0, official split. Primary baseline: U-Net/ResNet34 pretrained. Secondary: DeepLabV3+/ResNet50. External crop/field datasets: SorghumWeedDataset and EWIS1. WeedMap is optional and requires a distinct multispectral adapter plus commercial-use permissions. DeepWeeds is classification-only and is not a segmentation comparison.

Primary metrics: per-class IoU/Dice, mIoU, weed precision/recall/F1, pixel accuracy, confusion matrix. Secondary metrics: latency/FPS, parameters, model size, ECE, Brier score, uncertainty-error association, simulated false-spray/missed-weed/crop-overlap counts.

Use at least three seeds. Preserve source-level grouping. Compare zero-shot external-domain performance separately from fine-tuned transfer. Never optimize against test results.
