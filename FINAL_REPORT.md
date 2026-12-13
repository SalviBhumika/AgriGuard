# AgriGuard current completion report

## Completed software
- PyTorch segmentation trainer with live per-epoch logs and learning-rate schedule.
- U-Net and DeepLabV3+ model selection through segmentation-models-pytorch; TinyUNet smoke-test model.
- PhenoBench manifest creation with exact filename pairing and explicit partial-label policy.
- Canonical mask harmonisation for PhenoBench, Sorghum and EWIS1. WeedMap indexed-mask conversion is available, but multispectral model input still needs a separate adapter.
- Group-aware external manifests, metrics, confusion matrices, training accuracy/loss/LR plots, inference API, ONNX export, MC-dropout uncertainty, coordinate transform and conservative spray simulator.
- Multi-seed ablation runner and GitHub Actions test workflow.

## Datasets
PhenoBench v1.1.0 is the primary benchmark. SorghumWeedDataset and EWIS1 are the two RGB segmentation external datasets. WeedMap is an optional multispectral research dataset with non-commercial-use restrictions. DeepWeeds is classification-only.

## Actual results
No genuine agricultural model training or evaluation has been completed in this execution environment. The runtime has CPU-only PyTorch and internet DNS is unavailable for the 7.6 GB PhenoBench or other dataset downloads. Do not report 90%+ accuracy as achieved. The only local model execution was a synthetic TinyUNet smoke test.

## How to complete empirical runs
Download the datasets from their official pages, use the manifest scripts, install requirements in a GPU runtime, run scripts/run_phenobench.sh, then run scripts/run_ablations.py with at least seeds 42,43,44. Evaluate the locked external test manifests zero-shot and record all metrics from results JSON/CSV. A GPU Colab/Kaggle runtime is recommended.

## Acceptance
- Repository structure and core pipeline: PASS (files committed; CI status to be checked)
- Dataset downloads and real annotations: BLOCKED (network unavailable in this runtime)
- Real training and agricultural metrics: BLOCKED
- Training curves, LR, pixel accuracy plots, metrics and confusion matrix code: PASS (synthetic smoke testing only)
- Multi-dataset comparison: PARTIAL (datasets and adapters/protocol documented; no empirical table yet)
- API and robotics prototype: PARTIAL (software implemented; needs checkpoint and hardware integration)


## Additional implementation and verification
The four RGB segmentation benchmarks are PhenoBench, SorghumWeedDataset, EWIS1 and CWF788. CWF788 has 788 image/mask pairs and preserves train/validation/test metadata on the Hub; its mask IDs are not explained in its card, so the code requires explicit ID inspection and mapping before training. WeedMap remains an optional multispectral research dataset with non-commercial-use restrictions; DeepWeeds is classification only.

A synthetic 5-epoch CPU TinyUNet run on 16 generated toy images verified the live training loop and artifact creation. This is a pipeline smoke test only, not a crop–weed result. The local test suite previously passed 9 tests. An earlier GitHub Actions run passed; the expanded workflow including CWF-specific mapping tests is still in progress.

## Environment limitation
This execution runtime has CPU-only PyTorch and cannot resolve external dataset hosts by DNS. No official dataset archive could be downloaded here. Consequently no genuine PhenoBench/Sorghum/EWIS1/CWF788 accuracy, mIoU, confusion matrix or ablation results are claimed. Run the commands in README in Colab/Kaggle with the real datasets to populate those tables.
