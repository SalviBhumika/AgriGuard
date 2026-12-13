from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import imageio.v2 as imageio
import numpy as np
import pandas as pd

from src.inference.predict import load_checkpoint
from src.robotics.spraying_demo import run_spraying_demo


def resolve_path(manifest_path: Path, value: str) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (manifest_path.parent / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a short MP4 demo from a validation manifest."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="results/agriguard_spraying_demo.mp4")
    parser.add_argument("--summary-json", default="results/agriguard_spraying_demo_video.json")
    parser.add_argument("--max-frames", type=int, default=12)
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence", type=float, default=0.80)
    parser.add_argument("--crop-buffer", type=int, default=3)
    args = parser.parse_args()

    if args.max_frames < 1 or args.fps < 1:
        parser.error("--max-frames and --fps must be positive")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if args.crop_buffer < 0:
        parser.error("--crop-buffer must be >= 0")

    manifest_path = Path(args.manifest).resolve()
    frame_table = pd.read_csv(manifest_path)
    if "image_path" not in frame_table.columns:
        raise ValueError("Manifest must contain an image_path column.")
    frame_table = frame_table.sample(
        n=min(args.max_frames, len(frame_table)),
        random_state=args.seed,
    ).reset_index(drop=True)

    model, checkpoint, device = load_checkpoint(args.checkpoint)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "manifest": str(manifest_path),
        "seed": args.seed,
        "frames_requested": len(frame_table),
        "fps": args.fps,
        "confidence_threshold": args.confidence,
        "crop_buffer_pixels": args.crop_buffer,
        "device": str(device),
        "frames": [],
        "note": (
            "Curated sample video from a validation manifest. The spray decision "
            "is a software simulation; no physical actuator is connected."
        ),
    }

    with imageio.get_writer(
        str(output),
        fps=args.fps,
        codec="libx264",
        quality=8,
        macro_block_size=16,
    ) as writer:
        for index, row in frame_table.iterrows():
            image_path = resolve_path(manifest_path, row["image_path"])
            fig, stats = run_spraying_demo(
                image_path, model, checkpoint, device,
                confidence=args.confidence,
                crop_buffer=args.crop_buffer,
            )
            fig.canvas.draw()
            frame = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[..., :3]
            writer.append_data(frame)
            import matplotlib.pyplot as plt
            plt.close(fig)

            stats["frame_index"] = int(index)
            summary["frames"].append(stats)
            print(
                f"Frame {index + 1}/{len(frame_table)}: "
                f"spray={stats['spray_area_percent']:.2f}% "
                f"reinspect={stats['reinspection_pixels']} "
                f"image={image_path.name}",
                flush=True,
            )

    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary["video_path"] = str(output)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Video saved: {output}")
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
