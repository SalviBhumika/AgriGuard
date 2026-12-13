from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.deployment.onnx_runtime import create_onnx_session, preprocess_image, resolve_image_size, run_onnx


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run AgriGuard ONNX segmentation with ONNX Runtime."
    )
    parser.add_argument("--model", required=True, help="Exported .onnx model")
    parser.add_argument("--image", required=True, help="Input RGB image")
    parser.add_argument("--out", default="results/edge_prediction.png")
    parser.add_argument("--image-size", type=int, default=None, help="Defaults to the ONNX export sidecar metadata.")
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    session = create_onnx_session(args.model, args.provider, args.threads)
    image_size = resolve_image_size(args.model, args.image_size)
    batch = preprocess_image(args.image, image_size)
    prediction, probabilities = run_onnx(session, batch)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(prediction[0]).save(output)
    counts = {str(i): int((prediction[0] == i).sum()) for i in range(3)}
    confidence = float(probabilities.max(axis=1).mean())
    print({
        "output": str(output),
        "providers": session.get_providers(),
        "image_size": image_size,
        "pixel_counts": counts,
        "mean_max_probability": confidence,
    })


if __name__ == "__main__":
    main()
