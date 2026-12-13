#!/usr/bin/env bash
set -euo pipefail

# Run from the AgriGuard repository root on a Jetson with tegrastats available.
MODEL="${1:?Usage: bash scripts/jetson/run_jetson_benchmark.sh model.onnx image.png [out_dir]}"
IMAGE="${2:?Usage: bash scripts/jetson/run_jetson_benchmark.sh model.onnx image.png [out_dir]}"
OUT_DIR="${3:-results/jetson}"
PROVIDER="${ORT_PROVIDER:-CPUExecutionProvider}"
THREADS="${ORT_THREADS:-0}"
RUNS="${BENCHMARK_RUNS:-100}"
WARMUP="${BENCHMARK_WARMUP:-10}"

mkdir -p "$OUT_DIR"
TEGRA_LOG="$OUT_DIR/tegrastats.log"
MODEL_JSON="$OUT_DIR/model_only.json"
PIPELINE_JSON="$OUT_DIR/image_to_mask.json"
SUMMARY_JSON="$OUT_DIR/jetson_benchmark_summary.json"

command -v tegrastats >/dev/null 2>&1 || {
  echo "tegrastats is unavailable. Run this script on a supported NVIDIA Jetson image." >&2
  exit 2
}

tegrastats --interval 1000 --logfile "$TEGRA_LOG" &
TEGRA_PID=$!
cleanup() {
  kill "$TEGRA_PID" 2>/dev/null || true
  wait "$TEGRA_PID" 2>/dev/null || true
}
trap cleanup EXIT

sleep 2

python -m src.deployment.benchmark_onnx \
  --model "$MODEL" --image "$IMAGE" --provider "$PROVIDER" \
  --threads "$THREADS" --warmup "$WARMUP" --runs "$RUNS" \
  --out-json "$MODEL_JSON"

python -m src.deployment.benchmark_onnx_e2e \
  --model "$MODEL" --image "$IMAGE" --provider "$PROVIDER" \
  --threads "$THREADS" --warmup "$WARMUP" --runs "$RUNS" \
  --out-json "$PIPELINE_JSON"

cleanup
trap - EXIT

python scripts/jetson/parse_tegrastats.py \
  --tegrastats "$TEGRA_LOG" \
  --model-only "$MODEL_JSON" \
  --image-to-mask "$PIPELINE_JSON" \
  --out "$SUMMARY_JSON"

echo "Jetson benchmark report: $SUMMARY_JSON"
