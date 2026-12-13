from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from src.deployment.onnx_runtime import create_onnx_session, preprocess_image, resolve_image_size, run_onnx


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark AgriGuard ONNX Runtime inference."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--image-size", type=int, default=None, help="Defaults to the ONNX export sidecar metadata.")
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--out-json", default="results/edge_benchmark.json")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be >= 1 and --warmup must be >= 0")

    session = create_onnx_session(args.model, args.provider, args.threads)
    image_size = resolve_image_size(args.model, args.image_size)
    batch = preprocess_image(args.image, image_size)
    for _ in range(args.warmup):
        run_onnx(session, batch)

    latencies_ms = []
    for _ in range(args.runs):
        start = time.perf_counter()
        run_onnx(session, batch)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    mean_ms = statistics.fmean(latencies_ms)
    results = {
        "model": str(Path(args.model).resolve()),
        "model_size_mb": Path(args.model).stat().st_size / (1024.0 * 1024.0),
        "input_image": str(Path(args.image).resolve()),
        "input_shape_nchw": list(batch.shape),
        "image_size": image_size,
        "provider": args.provider,
        "active_providers": session.get_providers(),
        "threads": args.threads,
        "warmup_runs": args.warmup,
        "measured_runs": args.runs,
        "latency_ms_mean": mean_ms,
        "latency_ms_median": statistics.median(latencies_ms),
        "latency_ms_p95": float(np.percentile(latencies_ms, 95)),
        "fps_single_image": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
        "platform": platform.platform(),
        "note": "Benchmark measures ONNX Runtime model inference only; it excludes image I/O and downstream actuation.",
    }
    output = Path(args.out_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
