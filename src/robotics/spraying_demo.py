from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.inference.predict import load_checkpoint, predict_image
from src.robotics.spraying_simulator import simulate_spraying


CLASS_COLORS = np.asarray(
    [[35, 39, 46], [35, 190, 95], [238, 82, 54]],
    dtype=np.uint8,
)
ACTION_COLORS = {
    "no_spray": np.asarray([125, 132, 142], dtype=np.uint8),
    "spray": np.asarray([245, 55, 45], dtype=np.uint8),
    "reinspect": np.asarray([255, 205, 55], dtype=np.uint8),
    "crop_buffer": np.asarray([45, 145, 245], dtype=np.uint8),
}


def build_action_visuals(
    rgb: np.ndarray,
    prediction: np.ndarray,
    simulation: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return a discrete action map and a field overlay."""
    action_map = np.empty((*prediction.shape, 3), dtype=np.uint8)
    action_map[:] = ACTION_COLORS["no_spray"]

    crop = prediction == 1
    spray = np.asarray(simulation["spray_mask"], dtype=bool)
    reinspect = np.asarray(simulation["reinspect_mask"], dtype=bool)
    crop_buffer = np.zeros_like(crop, dtype=bool)
    crop_buffer_region = np.asarray(simulation.get("crop_buffer_mask", []))
    if crop_buffer_region.shape == crop.shape:
        crop_buffer = crop_buffer_region.astype(bool)

    # Decision priority: crop protection > reinspection > spray > no spray.
    action_map[spray] = ACTION_COLORS["spray"]
    action_map[reinspect] = ACTION_COLORS["reinspect"]
    action_map[crop_buffer] = ACTION_COLORS["crop_buffer"]

    overlay = rgb.astype(np.float32).copy()
    overlay[spray] = 0.40 * overlay[spray] + 0.60 * ACTION_COLORS["spray"]
    overlay[reinspect] = (
        0.40 * overlay[reinspect] + 0.60 * ACTION_COLORS["reinspect"]
    )
    overlay[crop_buffer] = (
        0.55 * overlay[crop_buffer] + 0.45 * ACTION_COLORS["crop_buffer"]
    )
    return action_map, np.clip(overlay, 0, 255).astype(np.uint8)


def run_spraying_demo(
    image_path: str | Path,
    model,
    checkpoint: dict[str, Any],
    device,
    *,
    confidence: float = 0.80,
    crop_buffer: int = 3,
) -> tuple[plt.Figure, dict[str, Any]]:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    with Image.open(image_path) as opened:
        original = opened.convert("RGB")
        original_size = original.size

    prediction, probabilities = predict_image(
        original, model, device, int(checkpoint["image_size"])
    )
    size = int(checkpoint["image_size"])
    resized_rgb = np.asarray(
        original.resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )

    simulation = simulate_spraying(
        prediction,
        probabilities,
        confidence=confidence,
        crop_buffer=crop_buffer,
    )

    # Re-create the protected crop-buffer region for clear visualization.
    from scipy.ndimage import binary_dilation

    crop_region = prediction == 1
    protected_region = (
        binary_dilation(crop_region, iterations=int(crop_buffer))
        if crop_buffer > 0 else crop_region
    )
    simulation["crop_buffer_mask"] = protected_region

    segmentation_rgb = CLASS_COLORS[prediction]
    action_rgb, overlay_rgb = build_action_visuals(
        resized_rgb, prediction, simulation
    )

    total = int(prediction.size)
    spray_pixels = int(simulation["spray_pixels"])
    reinspect_pixels = int(simulation["reinspect_pixels"])
    no_spray_pixels = int(simulation["no_spray_mask"].sum())
    stats = {
        "input_image": str(image_path),
        "original_width": int(original_size[0]),
        "original_height": int(original_size[1]),
        "model_input_size": size,
        "device": str(device),
        "weed_confidence_threshold": float(confidence),
        "crop_buffer_pixels": int(crop_buffer),
        "predicted_background_pixels": int((prediction == 0).sum()),
        "predicted_crop_pixels": int((prediction == 1).sum()),
        "predicted_weed_pixels": int((prediction == 2).sum()),
        "spray_pixels": spray_pixels,
        "spray_area_percent": 100.0 * spray_pixels / max(total, 1),
        "no_spray_pixels": no_spray_pixels,
        "reinspection_pixels": reinspect_pixels,
        "protected_crop_buffer_pixels": int(protected_region.sum()),
        "decision": "simulation_only_no_physical_actuation",
    }

    fig, axes = plt.subplots(1, 4, figsize=(18, 5), constrained_layout=True)
    panels = [
        (resized_rgb, "1. Original field image"),
        (segmentation_rgb, "2. Model segmentation"),
        (action_rgb, "3. Spray / no-spray decision"),
        (overlay_rgb, "4. Decisions over field image"),
    ]
    for ax, (panel, title) in zip(axes, panels):
        ax.imshow(panel)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    legend_items = [
        ("Background", CLASS_COLORS[0]),
        ("Crop", CLASS_COLORS[1]),
        ("Weed", CLASS_COLORS[2]),
        ("Spray", ACTION_COLORS["spray"]),
        ("No spray", ACTION_COLORS["no_spray"]),
        ("Reinspect", ACTION_COLORS["reinspect"]),
        ("Crop safety buffer", ACTION_COLORS["crop_buffer"]),
    ]
    legend_text = "   ".join(
        f"{name}: #{color[0]:02X}{color[1]:02X}{color[2]:02X}"
        for name, color in legend_items
    )
    fig.suptitle(
        f"AgriGuard spraying simulation | weed threshold={confidence:.2f} | "
        f"spray area={stats['spray_area_percent']:.2f}%",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(0.5, -0.025, legend_text, ha="center", va="top", fontsize=8)
    fig.text(
        0.5, -0.07,
        "SIMULATION ONLY — no physical sprayer or actuator is connected.",
        ha="center", va="top", color="darkred", fontsize=9, fontweight="bold",
    )
    return fig, stats


def render_one(
    image_path: str | Path,
    model,
    checkpoint: dict[str, Any],
    device,
    output_path: str | Path,
    confidence: float,
    crop_buffer: int,
) -> dict[str, Any]:
    fig, stats = run_spraying_demo(
        image_path, model, checkpoint, device,
        confidence=confidence, crop_buffer=crop_buffer,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    stats["visualization_path"] = str(output)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualise AgriGuard crop/weed segmentation and simulated spray decisions."
    )
    parser.add_argument("--image", required=True, help="Input field image.")
    parser.add_argument("--checkpoint", required=True, help="Trained best.pt checkpoint.")
    parser.add_argument("--out", default="results/spraying_demo.png")
    parser.add_argument("--json-out", default="results/spraying_demo.json")
    parser.add_argument("--confidence", type=float, default=0.80)
    parser.add_argument("--crop-buffer", type=int, default=3)
    args = parser.parse_args()
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")
    if args.crop_buffer < 0:
        parser.error("--crop-buffer must be >= 0")

    model, checkpoint, device = load_checkpoint(args.checkpoint)
    stats = render_one(
        args.image, model, checkpoint, device,
        args.out, args.confidence, args.crop_buffer,
    )
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
