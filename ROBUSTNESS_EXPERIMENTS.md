# Robustness experiments

## Purpose

Measure how the fixed AgriGuard checkpoint responds to controlled changes in validation images. The runner evaluates the same selected images under a clean condition and synthetic corruptions, then reports changes in mean IoU, weed IoU, precision, recall and F1.

## Conditions

| Condition | Synthetic change |
|---|---|
| clean | Unmodified resized RGB image |
| brightness_low | Multiply intensity by 0.55 |
| brightness_high | Multiply intensity by 1.35 |
| contrast_low | Reduce contrast around mid-grey |
| shadow_diagonal | Apply a soft-edged diagonal dark region |
| gaussian_noise | Add deterministic Gaussian pixel noise |
| gaussian_blur | Apply Gaussian spatial blur |
| occlusion_patch | Cover a central 20% × 20% patch with a constant dark colour |

These conditions are designed to be controlled and reproducible. They are not a substitute for real field imagery under different weather, crop growth stages, cameras, soil types or illumination conditions.

## Run a quick experiment

Start with 100 reproducibly selected validation images:

```bash
python scripts/evaluate_robustness.py \
  --manifest data/processed/phenobench/val.csv \
  --checkpoint runs/phenobench_unet_resnet34_seed42/best.pt \
  --output-dir results/robustness_seed42_100 \
  --max-samples 100 \
  --seed 42
```

For a full validation-manifest stress test, set `--max-samples 0`. The same sampled rows are used for every corruption condition.

Optional targeted run:

```bash
python scripts/evaluate_robustness.py \
  --manifest data/processed/phenobench/val.csv \
  --checkpoint runs/phenobench_unet_resnet34_seed42/best.pt \
  --output-dir results/robustness_lighting \
  --max-samples 100 \
  --conditions clean brightness_low brightness_high contrast_low shadow_diagonal
```

## Outputs

- `robustness_sample_manifest.csv`: exact selected image/mask rows.
- `robustness_summary.csv`: one row per image condition with key segmentation metrics and deltas versus clean.
- `robustness_results.json`: run configuration, environment/device, full metrics and confusion matrices.
- `confusion_<condition>.csv`: confusion matrix for each condition.

## How to interpret

For each corruption, compute the change from clean:

[
\Delta IoU_{weed}=IoU_{weed,condition}-IoU_{weed,clean}
]

A negative value indicates degradation under that synthetic condition. Report absolute clean and corrupted metrics, the change in percentage points, the sample count, seed, image size and checkpoint identifier. Do not report only a single averaged "robustness score"; different corruptions can affect precision and recall differently.

## Next step: real field robustness

After this controlled stress test, collect and label held-out images across:
- Different crop species, growth stages and weed types.
- Direct sunlight, overcast conditions, long shadows and dawn/dusk.
- Wet/dry soil, residue and visually cluttered backgrounds.
- Motion blur, camera height/angle and partial occlusion.
- Different fields, farms, cameras and seasons.

Keep all images from the same original capture/field sequence in one split to avoid leakage. Freeze a test split before tuning. Record camera metadata and environmental conditions where possible. Synthetic perturbations are useful for stress testing but must not be described as real field validation.
