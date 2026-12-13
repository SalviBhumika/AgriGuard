# Ablation study

After manifests are prepared, run scripts/run_ablations.py with --train-manifest, --val-manifest and --seeds 42,43,44.

| ID | Loss | Augmentation | Encoder | Schedule |
|---|---|---|---|---|
| A0 | CE | Off | ImageNet ResNet34 | Constant |
| A1 | CE + Dice | Off | ImageNet ResNet34 | Constant |
| A2 | CE + Dice | Brightness/contrast/hue | ImageNet ResNet34 | Cosine |
| A3 | CE + Dice | Brightness/contrast/hue | Random-init ResNet34 | Cosine |
| A4 | CE + Dice | Brightness/contrast/hue | ImageNet ResNet34 | Cosine; partial labels merged |
| A5/A6 | CE + Dice | Brightness/contrast/hue | ImageNet ResNet34 | Cosine; 384/640px |
| A7 | CE + Dice | Brightness/contrast/hue | ImageNet ResNet34 | ReduceLROnPlateau |

Change one factor at a time. All runs must share the same split, seeds and epoch budget. Report mean±standard deviation over at least three seeds. Never select or tune a model against test metrics.
