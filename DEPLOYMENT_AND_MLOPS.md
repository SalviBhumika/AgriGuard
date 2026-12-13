# AgriGuard deployment, edge inference and MLOps

This document describes the repository's deployable inference path and the evidence still required before calling a system production-ready.

## 1. Inference API

The FastAPI service loads a trained checkpoint from `AGRIGUARD_CHECKPOINT` and provides:

- `GET /health/live`: process liveness.
- `GET /health/ready`: readiness; returns HTTP 503 until the checkpoint loads.
- `GET /health`: backward-compatible health information.
- `GET /metrics`: Prometheus text-format request, error, latency and predicted-weed-area metrics.
- `POST /predict`: accepts an image upload and returns a PNG segmentation mask (base64), class pixel counts, predicted weed-area fraction, confidence summary and inference latency.

The service validates image uploads, enforces a configurable upload-size limit, serialises access to the shared model instance and writes JSONL inference events.

### Run locally

Install the API dependencies and ensure the trained checkpoint is available:

```bash
pip install -r requirements-deploy.txt
# Install a CPU or CUDA PyTorch build suitable for the host.
export AGRIGUARD_CHECKPOINT=/absolute/path/to/best.pt
export AGRIGUARD_MONITOR_LOG=/absolute/path/to/logs/inference.jsonl
uvicorn src.deployment.api:app --host 0.0.0.0 --port 8000
```

Check readiness and request a prediction:

```bash
curl -i http://localhost:8000/health/ready
curl -F "file=@sample_field.png" http://localhost:8000/predict
curl http://localhost:8000/metrics
```

### Run with Docker

Build the CPU inference image:

```bash
docker build -f Dockerfile.api -t agriguard-api:local .
```

Run it with the checkpoint and telemetry directory mounted from the host:

```bash
mkdir -p deployment-logs
docker run --rm -p 8000:8000 \
  -e AGRIGUARD_CHECKPOINT=/models/best.pt \
  -e AGRIGUARD_MONITOR_LOG=/data/inference.jsonl \
  -v "$PWD/runs/phenobench_unet_resnet34_seed42/best.pt:/models/best.pt:ro" \
  -v "$PWD/deployment-logs:/data" \
  agriguard-api:local
```

The container is a reproducible packaging path, not evidence of a deployed public production service. Add authentication, TLS termination, rate limiting, a managed secret/checkpoint store and an operational rollout strategy before exposing it to untrusted networks.

## 2. Edge-device inference using ONNX Runtime

Export the trained PyTorch checkpoint in an environment with the training dependencies:

```bash
python -m src.deployment.export_onnx \
  --checkpoint runs/phenobench_unet_resnet34_seed42/best.pt \
  --out runs/agriguard_unet_resnet34_512.onnx
```

Install the lightweight ONNX Runtime environment on the target host:

```bash
pip install -r requirements-edge.txt
```

Check output agreement with PyTorch before benchmarking:

```bash
python -m src.deployment.validate_onnx_parity \
  --checkpoint /path/to/best.pt \
  --model runs/agriguard_unet_resnet34_512.onnx \
  --image sample_field.png \
  --provider CPUExecutionProvider
```

Run a segmentation prediction using the CPU execution provider:

```bash
python -m src.deployment.onnx_inference \
  --model runs/agriguard_unet_resnet34_512.onnx \
  --image sample_field.png \
  --image-size 512 \
  --provider CPUExecutionProvider \
  --out results/edge_prediction.png
```

Benchmark warm inference latency and throughput:

```bash
python -m src.deployment.benchmark_onnx \
  --model runs/agriguard_unet_resnet34_512.onnx \
  --image sample_field.png \
  --image-size 512 \
  --provider CPUExecutionProvider \
  --warmup 10 --runs 100 \
  --out-json results/edge_benchmark.json
```

The benchmark reports mean/median/p95 latency, single-image FPS, model file size, provider and host platform. It measures model inference only and excludes image capture, file I/O, network transfer and actuator latency. Use the ONNX Runtime build/provider supported by the actual edge target (for example, the specific ARM or accelerator runtime); do not assume that a laptop CPU benchmark represents a Jetson, Raspberry Pi or other field device.

For numerical validation, run the PyTorch and ONNX models on the same fixed validation images and report mask agreement and metric deltas before replacing the PyTorch path.

## 3. Experiment tracking and training reproducibility

Each training run already records:

- `config.json`: command-line parameters and effective device/batch configuration.
- `history.csv`: per-epoch train/validation loss, pixel accuracy, mIoU, weed IoU/precision/recall/F1, learning rate and duration.
- `best.pt`: best checkpoint selected by validation weed F1.
- `last.pt`: resumable checkpoint containing model, optimiser, scheduler, AMP scaler, history and RNG states.
- `summary.json`: run completion summary.

The experiment tracking extension adds:

- `run_metadata.json`: source Git revision (when available), Python/library versions, platform/GPU details, run configuration and SHA-256 hashes of train/validation manifests.
- `events.jsonl`: machine-readable run-start, epoch-completed and run-finished events.

Keep the manifests, run directory and source revision together when archiving an experiment. A manifest hash identifies the manifest file; it does not freeze the underlying image/mask files, so preserve the dataset version and its licence/source documentation as well.

## 4. Runtime monitoring and limitations

The API exposes counters for total prediction requests, successful inferences and errors; mean/last inference latency; and mean predicted weed-area fraction. It also appends success/error events to `AGRIGUARD_MONITOR_LOG` (JSON Lines).

Predicted weed-area fraction and confidence are **unlabelled proxy signals**, not ground-truth drift measurements. To implement meaningful model-quality monitoring, collect authorised labelled samples, compare input/output distributions against a documented reference period, periodically calculate weed precision/recall/IoU, define alert thresholds with agronomy stakeholders, and version/review any threshold changes. The current code does not automatically retrain, alert an operator, or establish data drift.

## 5. Deployment evidence checklist

Before describing AgriGuard as production-deployed, complete and document:

- Build and run the API container with the actual trained checkpoint.
- Exercise valid, corrupt, oversized and unsupported image requests.
- Confirm readiness, monitoring output, restart behaviour and persistent log storage.
- Validate PyTorch-versus-ONNX output parity on a fixed image set.
- Benchmark on the intended physical edge device and report its exact hardware, runtime/provider, input size, latency and power/resource conditions.
- Add authentication, TLS, rate limiting, access-controlled model/data storage and operational alerting for the intended environment.
- Test the complete camera-to-mask-to-spraying workflow, including crop-protection interlocks, before any field actuation.

Until those checks are completed, describe the repository as **deployment-ready tooling / an edge-inference prototype**, not as a production system or a physically validated edge deployment.
