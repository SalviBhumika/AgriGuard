from __future__ import annotations

import argparse
import io
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.deployment.onnx_runtime import (
    create_onnx_session,
    preprocess_image,
    resolve_image_size,
    run_onnx,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark ONNX image-to-mask latency including decode, preprocessing and mask encoding."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--out-json", default="results/edge_e2e_benchmark.json")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be >= 1 and --warmup must be >= 0")

    session = create_onnx_session(args.model, args.provider, args.threads)
    image_size = resolve_image_size(args.model, args.image_size)

    def full_image_to_mask() -> None:
        # Includes file decoding, resize, normalization, ONNX inference,
        # softmax/argmax, and in-memory PNG mask encoding.
        batch = preprocess_image(args.image, image_size)
        prediction, _ = run_onnx(session, batch)
        encoded = io.BytesIO()
        Image.fromarray(prediction[0]).save(encoded, format="PNG")

    for _ in range(args.warmup):
        full_image_to_mask()

    latencies_ms = []
    for _ in range(args.runs):
        started = time.perf_counter()
        full_image_to_mask()
        latencies_ms.append((time.perf_counter() - started) * 1000.0)

    mean_ms = statistics.fmean(latencies_ms)
    result = {
        "measurement": "image_to_mask_end_to_end_software_pipeline",
        "model": str(Path(args.model).resolve()),
        "input_image": str(Path(args.image).resolve()),
        "image_size": image_size,
        "input_shape_nchw": [1, 3, image_size, image_size],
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
        "includes": [
            "image file read and decode",
            "resize and ImageNet normalisation",
            "ONNX Runtime model inference",
            "softmax and argmax",
            "in-memory PNG mask encoding",
        ],
        "excludes": [
            "camera capture and sensor transfer",
            "network transport",
            "robot localisation and coordinate calibration",
            "nozzle communication and actuator response",
        ],
    }
    output = Path(args.out_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
