# Results policy

No authentic agricultural benchmark result is present at repository initialisation. CI and synthetic smoke tests establish code function only.

The trainer must write per-epoch CSV, resolved config JSON, learning curves, LR plot, validation metrics and confusion matrix. Evaluation writes JSON metrics, CSV confusion matrix and a plot.

| Dataset/task | Split | Model | Pixel accuracy | mIoU | Crop IoU | Weed IoU | Weed F1 | Seeds |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PhenoBench | Official validation | | | | | | | |
| Sorghum | Source-image group test | | | | | | | |
| EWIS1 | Flight/image group test | | | | | | | |
| CWF788 | Official source test split | | | | | | | |
| WeedMap | Flight/orthomosaic | | | | | | | |
| DeepWeeds classification | Official test | | N/A | N/A | N/A | N/A | N/A |

90%+ accuracy is an objective, not a guarantee. Background prevalence can inflate pixel accuracy; foreground IoU and weed recall/F1 are primary. Fill rows only from actual evaluation output and label in-domain, zero-shot or fine-tuned results.
