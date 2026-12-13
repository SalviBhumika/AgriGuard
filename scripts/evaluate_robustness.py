from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from src.evaluation.metrics import confusion_matrix_np, metrics_from_confusion
from src.inference.predict import load_checkpoint


def corrupt_rgb(image: np.ndarray, condition: str, seed: int = 42) -> np.ndarray:
    """Apply deterministic synthetic stress conditions to an RGB uint8 image."""
    source = np.asarray(image, dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)

    if condition == "clean":
        result = source
    elif condition == "brightness_low":
        result = source * 0.55
    elif condition == "brightness_high":
        result = source * 1.35
    elif condition == "contrast_low":
        result = (source - 0.5) * 0.55 + 0.5
    elif condition == "shadow_diagonal":
        h, w = source.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        distance = np.abs(yy - (0.28 * xx + 0.35 * h))
        core = 0.16 * h
        feather = max(1.0, 0.08 * h)
        shadow = np.clip((core + feather - distance) / feather, 0.0, 1.0)
        result = source * (1.0 - 0.52 * shadow[..., None])
    elif condition == "gaussian_noise":
        result = source + rng.normal(0.0, 0.035, size=source.shape)
    elif condition == "gaussian_blur":
        result = gaussian_filter(source, sigma=(1.1, 1.1, 0.0))
    elif condition == "occlusion_patch":
        result = source.copy()
        h, w = source.shape[:2]
        patch_h, patch_w = max(1, int(0.20 * h)), max(1, int(0.20 * w))
        top, left = (h - patch_h) // 2, (w - patch_w) // 2
        result[top:top + patch_h, left:left + patch_w] = np.asarray(
            [0.18, 0.20, 0.16], dtype=np.float32
        )
    else:
        raise ValueError(
            f"Unknown corruption {condition!r}; supported conditions are: "
            "clean, brightness_low, brightness_high, contrast_low, "
            "shadow_diagonal, gaussian_noise, gaussian_blur, occlusion_patch"
        )

    return np.clip(result * 255.0, 0, 255).astype(np.uint8)


def image_to_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    values = image.astype(np.float32) / 255.0
    values = (values - np.asarray([0.485, 0.456, 0.406], np.float32)) / np.asarray(
        [0.229, 0.224, 0.225], np.float32
    )
    return torch.from_numpy(values.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)


def resize_pair(image_path: Path, mask_path: Path, image_size: int):
    with Image.open(image_path) as handle:
        image = np.asarray(
            handle.convert("RGB").resize(
                (image_size, image_size), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )
    with Image.open(mask_path) as handle:
        mask = np.asarray(
            handle.resize(
                (image_size, image_size), Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )
    if mask.ndim != 2:
        raise ValueError(f"Expected canonical single-channel mask: {mask_path}")
    valid_ids = {0, 1, 2, 255}
    actual_ids = set(np.unique(mask).astype(int).tolist())
    if not actual_ids.issubset(valid_ids):
        raise ValueError(
            f"Unharmonised mask labels in {mask_path}: {sorted(actual_ids - valid_ids)}"
        )
    return image, mask


def evaluate_condition(
    model,
    device: torch.device,
    samples: list[tuple[Path, Path]],
    image_size: int,
    condition: str,
    seed: int,
) -> dict:
    confusion = np.zeros((3, 3), dtype=np.int64)
    for sample_index, (image_path, mask_path) in enumerate(samples):
        image, mask = resize_pair(image_path, mask_path, image_size)
        stressed = corrupt_rgb(image, condition, seed + sample_index)
        input_tensor = image_to_tensor(stressed, device)
        with torch.inference_mode():
            logits = model(input_tensor)
            prediction = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        confusion += confusion_matrix_np(mask, prediction, num_classes=3)

    metrics = metrics_from_confusion(confusion)
    return {
        "condition": condition,
        "samples": len(samples),
        "pixel_accuracy": metrics["pixel_accuracy"],
        "mean_iou": metrics["mean_iou"],
        "background_iou": metrics["per_class_iou"][0],
        "crop_iou": metrics["per_class_iou"][1],
        "weed_iou": metrics["weed_iou"],
        "weed_precision": metrics["weed_precision"],
        "weed_recall": metrics["weed_recall"],
        "weed_f1": metrics["weed_f1"],
        "confusion_matrix": metrics["confusion_matrix"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stress-test a crop/weed segmentation checkpoint under synthetic image corruptions."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="results/robustness")
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=[
            "clean", "brightness_low", "brightness_high", "contrast_low",
            "shadow_diagonal", "gaussian_noise", "gaussian_blur", "occlusion_patch",
        ],
    )
    args = parser.parse_args()
    if args.max_samples < 0:
        parser.error("--max-samples must be >= 0 (0 means all manifest rows)")

    model, checkpoint, device = load_checkpoint(args.checkpoint)
    image_size = int(args.image_size or checkpoint["image_size"])
    manifest_path = Path(args.manifest).resolve()
    frame = pd.read_csv(manifest_path)
    required = {"image_path", "mask_path"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Manifest must contain columns: {sorted(required)}")
    if args.max_samples and len(frame) > args.max_samples:
        frame = frame.sample(n=args.max_samples, random_state=args.seed).sort_index()

    def resolve(value: str) -> Path:
        path = Path(str(value))
        return path if path.is_absolute() else (manifest_path.parent / path).resolve()

    samples = [
        (resolve(row.image_path), resolve(row.mask_path))
        for row in frame.itertuples(index=False)
    ]
    missing = [
        str(path) for pair in samples for path in pair if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing manifest paths, first examples: {missing[:5]}")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "robustness_sample_manifest.csv", index=False)

    results = []
    for condition in args.conditions:
        row = evaluate_condition(
            model, device, samples, image_size, condition, args.seed
        )
        results.append(row)
        np.savetxt(
            output / f"confusion_{condition}.csv",
            np.asarray(row["confusion_matrix"], dtype=np.int64),
            delimiter=",",
            fmt="%d",
        )
        print(
            f"{condition:20s} mIoU={row['mean_iou']:.4f} "
            f"weed_IoU={row['weed_iou']:.4f} "
            f"weed_F1={row['weed_f1']:.4f} "
            f"P={row['weed_precision']:.4f} R={row['weed_recall']:.4f}",
            flush=True,
        )

    baseline = next((r for r in results if r["condition"] == "clean"), None)
    if baseline:
        for row in results:
            row["weed_iou_delta_vs_clean"] = row["weed_iou"] - baseline["weed_iou"]
            row["weed_f1_delta_vs_clean"] = row["weed_f1"] - baseline["weed_f1"]
            row["mean_iou_delta_vs_clean"] = row["mean_iou"] - baseline["mean_iou"]

    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "manifest": str(manifest_path),
        "seed": args.seed,
        "samples": len(samples),
        "image_size": image_size,
        "device": str(device),
        "conditions": results,
        "interpretation_note": (
            "These are deterministic synthetic stress tests on resized validation images. "
            "They are not real weather observations, field trials, or proof of operational robustness."
        ),
    }
    (output / "robustness_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    pd.DataFrame(results).drop(columns=["confusion_matrix"]).to_csv(
        output / "robustness_summary.csv", index=False
    )
    print(f"Saved robustness report to {output}")


if __name__ == "__main__":
    main()
