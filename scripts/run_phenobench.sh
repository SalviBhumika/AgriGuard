#!/usr/bin/env bash
set -euo pipefail
python -m pip install segmentation-models-pytorch albumentations scipy scikit-learn matplotlib pandas pillow pyyaml
python - <<'PY'
import torch
print("PyTorch",torch.__version__,"CUDA available:",torch.cuda.is_available())
if torch.cuda.is_available(): print(torch.cuda.get_device_name(0))
else: print("WARNING: CPU-only runtime; use a GPU runtime for 512px training.")
PY
: "${PHENOBENCH_ROOT:?Set PHENOBENCH_ROOT to the extracted official v1.1.0 directory}"
python -m src.data.build_phenobench_manifest --root "$PHENOBENCH_ROOT" --out data/processed --partial-policy ignore
python -m src.training.train --train-manifest data/processed/train.csv --val-manifest data/processed/val.csv --image-size 512 --batch-size 4 --epochs 50 --patience 10 --lr 1e-4 --architecture unet --encoder resnet34 --scheduler cosine --output runs/phenobench_unet_r34/best.pt
python -m src.evaluation.evaluate --manifest data/processed/val.csv --checkpoint runs/phenobench_unet_r34/best.pt --image-size 512 --output-dir results/phenobench_val
