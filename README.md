# AgriGuard 🌱

Reproducible crop–weed perception for agricultural robotics. AgriGuard implements semantic segmentation, cross-dataset testing, controlled ablations, epoch-by-epoch learning-rate tracking, uncertainty estimation and a conservative spraying simulator.

> **Scientific integrity:** >90% is a target, not a promised result. No benchmark score is hard-coded. Metrics and plots are written only after a real run on verified masks. A CPU synthetic smoke test is not agricultural evidence.

## Benchmarks

| Dataset | Task | Role | Important details |
|---|---|---|---|
| PhenoBench v1.1.0 | RGB semantic segmentation | Primary benchmark | 1,407 train / 772 validation images; semantics 0 background, 1 crop, 2 weed, 3 partial crop, 4 partial weed. Official archive is 7.6 GB. |
| SorghumWeedDataset_Segmentation | RGB semantic segmentation | Cross-crop transfer | 252 original images; label IDs 0 background, 1 sorghum, 2 grass, 3 broadleaf weed. 5,555 pixel-labelled segments are derived from these original samples; split by original source before patching. |
| CWF788 | RGB semantic segmentation | Additional small external benchmark (788 images, original split metadata preserved; inspect class IDs before mapping) | MIT |
| EWIS1 | RGB semantic segmentation | External field/crop validation | 88 manually annotated images from multiple sorghum and maize flights; masks use crop RGB (31,119,180), weed RGB (255,127,14), transparent background. |
| WeedMap | Multispectral semantic weed mapping | Optional research-only sensor benchmark (not in the core four) | ETH Zurich dataset; non-commercial-use restrictions apply. |

DeepWeeds is an optional 9-class image-classification experiment, not a segmentation benchmark. **Core four segmentation datasets:** PhenoBench, SorghumWeedDataset, EWIS1 and CWF788. WeedMap is optional and restricted; DeepWeeds is classification-only. See [DATASETS.md](DATASETS.md) for source URLs, licences, citations and adapter status.

## One-click Colab Free runner

Open the [AgriGuard Colab GPU notebook](https://colab.research.google.com/github/SalviBhumika/AgriGuard/blob/main/notebooks/00_colab_free_gpu_runner.ipynb). Select Runtime → Change runtime type → GPU if available, mount Drive, and run the notebook cells. It downloads/validates PhenoBench, trains U-Net and saves resumable checkpoints to Drive. The notebook is configured for 384px, batch 4 and 100 total epochs with early stopping. Free-tier GPU access and session lifetime are not guaranteed.

## Run on your Tesla T4 Colab runtime

Open the [AgriGuard T4 GPU notebook](https://colab.research.google.com/github/SalviBhumika/AgriGuard/blob/main/notebooks/00_colab_t4_gpu_training.ipynb). It checks CUDA, mounts Drive, downloads and checksum-verifies PhenoBench v1.1.0, builds manifests, trains U-Net/ResNet34 for 50 epochs with early stopping, saves checkpoints and plots to Drive, and prints the measured validation metrics. Start at 512×512, batch 4.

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
python -m src.training.train --train-manifest data/processed/train.csv --val-manifest data/processed/val.csv --image-size 384 --batch-size 4 --epochs 100 --patience 10 --lr 1e-4 --architecture unet --encoder resnet34 --scheduler cosine --output runs/phenobench_unet_r34/best.pt
python -m src.evaluation.evaluate --manifest data/processed/val.csv --checkpoint runs/phenobench_unet_r34/best.pt --image-size 384
```

Each epoch prints train/validation loss, train/validation pixel accuracy, mIoU, weed IoU/F1/precision/recall, current learning rate, epoch duration, and checkpoint status. Output includes CSV history, loss curve, train/validation accuracy curve, LR plot, validation confusion matrix, JSON metrics, the best checkpoint (`best.pt`) and a full resumable training checkpoint (`last.pt`) saved after every completed epoch.

## Export Hugging Face datasets

SorghumWeedDataset:
```bash
pip install datasets
python -m src.data.export_hf_dataset --dataset Project-AgML/sorghum_weed_segmentation --out data/raw/sorghum
python -m src.data.harmonize_hf_manifest --raw-manifest data/raw/sorghum/raw_manifest.csv --out data/processed/sorghum --crop-ids 1 --weed-ids 2,3 --background-ids 0
```

CWF788: first export and inspect `data/raw/cwf788/mask_inspection.json`; do not assume which raw ID denotes crop versus weed.
```bash
python -m src.data.export_hf_dataset --dataset Project-AgML/CWF788_weed_segmentation --out data/raw/cwf788
# After inspecting original masks and metadata, substitute the verified raw class IDs:
python -m src.data.harmonize_hf_manifest --raw-manifest data/raw/cwf788/raw_manifest.csv --out data/processed/cwf788 --crop-ids <verified_crop_id> --weed-ids <verified_weed_id> --background-ids <verified_background_id>
```

## Cross-dataset evaluation

After training on PhenoBench and preparing the three external harmonized manifests, run `python scripts/evaluate_cross_dataset.py --checkpoint runs/phenobench_unet_r34/best.pt --manifests phenobench=data/processed/val.csv sorghum=data/processed/sorghum/test.csv ewis1=data/processed/ewis1/test.csv cwf788=data/processed/cwf788/test.csv --image-size 512`. This applies the same frozen checkpoint to each dataset (zero-shot transfer); it does not fine-tune between evaluations. The script writes a combined CSV plus separate metrics and confusion matrices.

EWIS1 manifest creation: `python -m src.data.build_external_manifest --dataset ewis1 --images-root /path/to/images --masks-root /path/to/masks --out data/processed/ewis1 --test-fraction 0.2`. Exact basename pairing is enforced.

## Multi-seed ablations

Run `python scripts/run_ablations.py --train-manifest data/processed/train.csv --val-manifest data/processed/val.csv --epochs 40 --image-size 512 --batch-size 8 --seeds 42,43,44 --include-deeplab`, then `python scripts/summarize_ablations.py`. For the partial-label merge ablation, build a second PhenoBench manifest with `--partial-policy merge` and pass both `--merged-train-manifest` and `--merged-val-manifest`.

### Resume after a free Colab runtime ends

The trainer writes `last.pt` after each epoch. Keep the `runs/` folder on Google Drive and restart with the same settings plus:
```bash
python -m src.training.train --train-manifest data/processed/train.csv --val-manifest data/processed/val.csv --image-size 384 --batch-size 4 --epochs 100 --patience 10 --lr 1e-4 --architecture unet --encoder resnet34 --scheduler cosine --output runs/phenobench_unet_r34/best.pt --resume runs/phenobench_unet_r34/last.pt
```
`--epochs 100` is the total target epoch count, not 100 extra epochs. The resume file restores model, optimizer, scheduler, AMP scaler, best-score/early-stop state, history and RNG state.

## Recruiter demo and architecture

Run the [Colab recruiter demo and robustness notebook](https://colab.research.google.com/github/SalviBhumika/AgriGuard/blob/main/notebooks/04_recruiter_demo_and_robustness.ipynb) to generate the PNG/MP4 spraying simulation outputs and an initial synthetic stress-test report from an existing checkpoint.


- [Architecture diagram and component responsibilities](docs/architecture.md)
- [Recruiter demonstration: setup, spraying simulator and video generation](DEMO.md)
- [Kilter ML Engineer role alignment and evidence gaps](docs/kilter_application_fit.md)

The spraying simulator converts model weed probabilities into a simulated action map using a configurable weed-confidence threshold and crop-protection buffer. It visualises spray, no-spray, crop-buffer and reinspection regions. It is a software simulation only; it is not connected to a robot, nozzle or actuator, and the pixel buffer is not calibrated to physical ground distance.

Generate a single-image visual report:

```bash
python -m src.robotics.spraying_demo \
  --image /path/to/field_image.png \
  --checkpoint /path/to/best.pt \
  --out results/spraying_demo.png \
  --json-out results/spraying_demo.json
```

Generate a deterministic validation-sample video (install `requirements-demo.txt` first):

```bash
python -m scripts.create_spraying_demo_video \
  --manifest data/processed/phenobench/val.csv \
  --checkpoint /path/to/best.pt \
  --out results/agriguard_spraying_demo.mp4 \
  --max-frames 12 --fps 2 --seed 42
```

The video generator produces a demonstration artifact from sampled validation images. It is not an independent test-set benchmark.

## Robustness stress tests

Run deterministic synthetic stress conditions on a fixed, reproducibly sampled subset of the validation manifest:

```bash
python scripts/evaluate_robustness.py \
  --manifest data/processed/phenobench/val.csv \
  --checkpoint /path/to/best.pt \
  --output-dir results/robustness_seed42 \
  --max-samples 100 --seed 42
```

The report measures clean performance and changes under low/high brightness, low contrast, a synthetic diagonal shadow, Gaussian noise, Gaussian blur and an occlusion patch. These are controlled synthetic stress tests—not real weather, field-trial or environmental-robustness results. See [ROBUSTNESS_EXPERIMENTS.md](ROBUSTNESS_EXPERIMENTS.md).

## Jetson Orin Nano Super benchmark procedure

See [JETSON_TESTING.md](JETSON_TESTING.md). The procedure separates ONNX model-only inference from image-to-mask software latency and captures memory/GPU utilisation/power-rail telemetry through `tegrastats`. It requires the physical Jetson device and a Jetson-compatible ONNX Runtime installation. No physical Jetson measurements are claimed until a run report is recorded.

## API deployment, edge inference and MLOps

AgriGuard includes an inference API, model export and runtime monitoring workflow. See [DEPLOYMENT_AND_MLOPS.md](DEPLOYMENT_AND_MLOPS.md) for complete instructions.

- **Inference service:** `src.deployment.api` exposes prediction, liveness/readiness and Prometheus-format metrics endpoints. It validates image uploads and records JSONL inference events.
- **Container packaging:** build the CPU inference service with `docker build -f Dockerfile.api -t agriguard-api:local .`; mount a trained checkpoint at `/models/best.pt`.
- **Edge inference prototype:** export a checkpoint with `src.deployment.export_onnx`, then run `src.deployment.onnx_inference` or benchmark it with `src.deployment.benchmark_onnx` using ONNX Runtime.
- **Experiment provenance:** training runs record `config.json`, `run_metadata.json` (environment, source revision and manifest hashes), `history.csv`, `events.jsonl`, `summary.json`, and resumable checkpoints.
- **Runtime monitoring:** request/error counts, inference latency and predicted weed-area fraction are available at `/metrics`; per-inference events are written to JSONL.

These components provide deployment tooling and an edge-inference prototype. They do not establish a production service or a physically validated edge deployment. Hardware validation, security controls, operational alerting and end-to-end field testing remain required.

## Experiments

- Main baseline: U-Net + ImageNet ResNet34.
- Secondary baseline: DeepLabV3+ + ResNet50.
- Ablations: CE vs CE+Dice; augmentation off/on; pretrained vs scratch; partial-label ignore vs merge; resolution; LR scheduler.
- Cross-domain: train on PhenoBench, evaluate zero-shot on Sorghum and EWIS1 after validated adapters. Treat WeedMap separately because it is multispectral and has specific usage terms.
- Report per-class IoU/Dice, mIoU, weed precision/recall/F1 and confusion matrix. Pixel accuracy alone is not sufficient.

See [EXPERIMENTS.md](EXPERIMENTS.md), [ABLATION_RUNS.md](ABLATION_RUNS.md), [RESULTS_POLICY.md](RESULTS_POLICY.md), and [paper/](paper/).

## Recorded baseline and results policy

The measured [PhenoBench validation baseline](benchmarks/phenobench_val_seed42.json) records the supplied seed-42 U-Net/ResNet34 run: **87.48% mIoU, 68.58% weed IoU, 81.36% weed F1, and 33.04 model-only FPS on a Tesla T4**. These are validation/model-selection results because `best.pt` was selected by validation weed F1; they are not an independent held-out test score. The FPS excludes image loading, preprocessing, camera transfer and actuation. See [benchmark notes](benchmarks/README.md).

Do not fill result tables with target scores or smoke-test values. For publication-quality comparisons, repeat at least three seeds, report mean and standard deviation or confidence intervals, use a locked held-out test split, and never tune on test data. Keep PyTorch, ONNX CPU, ONNX Jetson and end-to-end pipeline measurements as separate benchmark records.

## Tests

```bash
python -m pytest -q
```

Datasets and trained weights are excluded from Git. See [.gitignore](.gitignore).

## Licence

Code is MIT licensed. Dataset licences remain separate; obey each source's attribution, share-alike and non-commercial terms.
