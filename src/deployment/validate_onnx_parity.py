from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.deployment.onnx_runtime import (
    create_onnx_session,
    preprocess_image,
    resolve_image_size,
    run_onnx,
)
from src.inference.predict import load_checkpoint


def compare_image(model, device, session, image_path: str | Path, image_size: int) -> dict:
    batch = preprocess_image(image_path, image_size)
    tensor = torch.from_numpy(batch).to(device)

    with torch.inference_mode():
        torch_probabilities = model(tensor).softmax(dim=1).cpu().numpy()

    onnx_prediction, onnx_probabilities = run_onnx(session, batch)
    torch_prediction = torch_probabilities.argmax(axis=1).astype(np.uint8)

    probability_delta = np.abs(torch_probabilities - onnx_probabilities)
    prediction_agreement = float(
        (torch_prediction == onnx_prediction).mean()
    )
    return {
        "image": str(Path(image_path).resolve()),
        "prediction_agreement_fraction": prediction_agreement,
        "prediction_agreement_percent": prediction_agreement * 100.0,
        "probability_max_absolute_difference": float(probability_delta.max()),
        "probability_mean_absolute_difference": float(probability_delta.mean()),
        "torch_weed_fraction": float((torch_prediction == 2).mean()),
        "onnx_weed_fraction": float((onnx_prediction == 2).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare PyTorch and ONNX Runtime predictions on identical images."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", action="append", required=True,
                        help="Image path; repeat this option for more images.")
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1e-3,
                        help="Maximum allowed absolute probability difference.")
    parser.add_argument("--minimum-agreement", type=float, default=0.999,
                        help="Minimum pixel prediction agreement fraction.")
    parser.add_argument("--out-json", default="results/onnx_parity.json")
    args = parser.parse_args()
    if args.tolerance < 0 or not 0 <= args.minimum_agreement <= 1:
        parser.error("Invalid tolerance or minimum agreement.")

    torch_model, checkpoint, device = load_checkpoint(args.checkpoint)
    image_size = resolve_image_size(args.model, int(checkpoint["image_size"]))
    session = create_onnx_session(args.model, args.provider, args.threads)

    per_image = [
        compare_image(torch_model, device, session, image, image_size)
        for image in args.image
    ]
    max_probability_delta = max(
        item["probability_max_absolute_difference"] for item in per_image
    )
    min_prediction_agreement = min(
        item["prediction_agreement_fraction"] for item in per_image
    )
    passed = (
        max_probability_delta <= args.tolerance
        and min_prediction_agreement >= args.minimum_agreement
    )

    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "onnx_model": str(Path(args.model).resolve()),
        "provider": args.provider,
        "active_providers": session.get_providers(),
        "image_size": image_size,
        "tolerance": args.tolerance,
        "minimum_agreement": args.minimum_agreement,
        "passed": bool(passed),
        "max_probability_absolute_difference": max_probability_delta,
        "minimum_prediction_agreement_fraction": min_prediction_agreement,
        "images": per_image,
    }
    output = Path(args.out_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(
            "ONNX parity checks failed; do not treat the export as validated."
        )


if __name__ == "__main__":
    main()
