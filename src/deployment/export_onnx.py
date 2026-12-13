from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.inference.predict import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export an AgriGuard PyTorch checkpoint to ONNX."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="runs/model.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    model, checkpoint, device = load_checkpoint(args.checkpoint)
    model.eval()
    image_size = int(checkpoint["image_size"])
    sample = torch.randn(1, 3, image_size, image_size, device=device)

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        sample,
        str(output_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
    )

    sidecar = {
        "model_file": output_path.name,
        "architecture": checkpoint.get("architecture"),
        "encoder": checkpoint.get("encoder"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "image_size": image_size,
        "num_classes": 3,
        "input_name": "image",
        "output_name": "logits",
        "input_layout": "NCHW",
        "input_dtype": "float32",
        "colour_space": "RGB",
        "resize": "bilinear",
        "normalization": {
            "scale": "1/255",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "opset": args.opset,
        "export_device": str(device),
    }
    sidecar_path = output_path.with_suffix(output_path.suffix + ".json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    print(f"ONNX model: {output_path}")
    print(f"Model metadata: {sidecar_path}")


if __name__ == "__main__":
    main()
