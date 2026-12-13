# AgriGuard 🌱

Reproducible crop–weed perception for agricultural robotics. AgriGuard implements semantic segmentation, cross-dataset testing, controlled ablations, epoch-by-epoch learning-rate tracking, uncertainty estimation and a conservative spraying simulator.

> **Scientific integrity:** >90% is a target, not a promised result. No benchmark score is hard-coded. Metrics and plots are written only after a real run on verified masks. A CPU synthetic smoke test is not agricultural evidence.

## Benchmarks

| Dataset | Task | Role | Important details |
|---|---|---|---|
| PhenoBench v1.1.0 | RGB semantic segmentation | Primary benchmark | 1,407 train / 772 validation images; semantics 0 background, 1 crop, 2 weed, 3 partial crop, 4 partial weed. Official archive is 7.6 GB. |
| SorghumWeedDataset_Segmentation | RGB semantic segmentation | Cross-crop transfer | 252 original images; label IDs 0 background, 1 sorghum, 2 grass, 3 broadleaf weed. 5,555 pixel-labelled segments are derived from these original samples; split by original source before patching. |
| EWIS1 | RGB semantic segmentation | External field/crop validation | 88 manually annotated images from multiple sorghum and maize flights; masks use crop RGB (31,119,180), weed RGB (255,127,14), transparent background. |
| WeedMap | Multispectral semantic weed mapping | Cross-sensor benchmark (adapter required) | ETH Zurich dataset; record states non-commercial use permitted. Do not assume commercial reuse permission. |

DeepWeeds is an optional 9-class image-classification experiment, not a segmentation benchmark. See [DATASETS.md](DATASETS.md) for source URLs, licences, citations and adapter status.

## Quick start (PhenoBench)

Python 3.10/3.11 recommended. GPU strongly recommended for full 512px training.

```bash
git clone https://github.com/SalviBhumika/AgriGuard.git
cd AgriGuard
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Download PhenoBench v1.1.0 from the [official dataset page](https://www.phenobench.org/dataset.html), extract it outside the repository, then:

```bash
python -m src.data.build_phenobench_manifest --root /path/to/PhenoBench-v110 --out data/processed --partial-policy ignore
python -m src.training.train --train-manifest data/processed/train.csv --val-manifest data/processed/val.csv --image-size 512 --batch-size 8 --epochs 40 --patience 8 --lr 1e-4 --architecture unet --encoder resnet34 --scheduler cosine --output runs/phenobench_unet_r34/best.pt
python -m src.evaluation.evaluate --manifest data/processed/val.csv --checkpoint runs/phenobench_unet_r34/best.pt --image-size 512
```

Each epoch prints train/validation loss, train/validation pixel accuracy, mIoU, weed IoU/F1/precision/recall, current learning rate, epoch duration, and checkpoint status. Output includes CSV history, loss curve, train/validation accuracy curve, LR plot, validation confusion matrix, JSON metrics and the best checkpoint.

## Experiments

- Main baseline: U-Net + ImageNet ResNet34.
- Secondary baseline: DeepLabV3+ + ResNet50.
- Ablations: CE vs CE+Dice; augmentation off/on; pretrained vs scratch; partial-label ignore vs merge; resolution; LR scheduler.
- Cross-domain: train on PhenoBench, evaluate zero-shot on Sorghum and EWIS1 after validated adapters. Treat WeedMap separately because it is multispectral and has specific usage terms.
- Report per-class IoU/Dice, mIoU, weed precision/recall/F1 and confusion matrix. Pixel accuracy alone is not sufficient.

See [EXPERIMENTS.md](EXPERIMENTS.md), [ABLATION_RUNS.md](ABLATION_RUNS.md), [RESULTS_POLICY.md](RESULTS_POLICY.md), and [paper/](paper/).

## Results policy

No genuine agricultural training results are committed yet. Do not fill result tables with target scores or smoke-test values. For publication-quality comparisons, repeat at least three seeds, report mean and standard deviation or confidence intervals, use a locked held-out test split, and never tune on test data.

## Tests

```bash
python -m pytest -q
```

Datasets and trained weights are excluded from Git. See [.gitignore](.gitignore).

## Licence

Code is MIT licensed. Dataset licences remain separate; obey each source's attribution, share-alike and non-commercial terms.
