# Experimental protocol

## Research question
Can crop–weed segmentation retain weed recall and precision under illumination, growth-stage, crop-species and sensor-domain shifts, with uncertainty guiding conservative robotic intervention?

## Split design
- PhenoBench official train/validation sets are the primary experiment. Also evaluate date-held-out performance using filename acquisition prefixes. It is one sugar-beet field, not independent geographic-site validation.
- Sorghum: preserve original 252 image IDs as groups. Split original images before creating patches; never randomly split 5,555 derived segments.
- EWIS1: group by original image / flight. Do not place tiles from one source image in both splits.
- WeedMap: group by flight, orthomosaic or dataset subset. Evaluate multispectral input separately.
- DeepWeeds: separate nine-class classification task.

## Models and settings
Primary: U-Net + ImageNet ResNet34. Secondary: DeepLabV3+ + ResNet50.
Initial config: 512px, AdamW LR 1e-4, weight decay 1e-4, Cross Entropy + Dice, batch 8 with CUDA OOM backoff, 40 epochs max, patience 8, seed 42, cosine annealing, mixed precision only on CUDA.

## Ablations
A0 CE only, no augmentation. A1 CE+Dice, no augmentation. A2 CE+Dice plus brightness/contrast/hue augmentation. A3 same as A2 with randomly initialized encoder. A4 partial labels merged instead of ignored. A5/A6 image size 384/640. A7 constant vs cosine vs ReduceLROnPlateau. A8 U-Net vs DeepLabV3+. Run seeds 42, 43 and 44 at minimum.

## Metrics
Confusion matrix, per-class IoU/Dice/precision/recall/F1, mIoU, pixel accuracy, weed precision/recall/F1, calibration ECE/Brier when implemented, latency/FPS, parameter count and checkpoint size. Pixel accuracy alone is misleading when background dominates.

## External validation
Train on PhenoBench and evaluate zero-shot on Sorghum and EWIS1 with no fine-tuning. This is a domain-shift test; do not directly compare it with in-domain validation. Target fine-tuning is a separate experiment. WeedMap requires multispectral model support and license review. DeepWeeds is a separate classification result.

## Robotics
Report false-spray pixels, missed-weed pixels, crop-overlap rate and abstain/reinspect fraction. This simulator does not prove herbicide savings.
