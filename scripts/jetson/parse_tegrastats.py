from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path


RAM_RE = re.compile(r"RAM\s+(\d+)\/(\d+)MB")
GPU_RE = re.compile(r"GR3D_FREQ\s+(\d+)%")
POWER_RE = re.compile(r"(?:VDD_IN|POM_5V_IN)\s+(\d+(?:\.\d+)?)(mW|W)")


def parse_tegrastats(path: str | Path) -> dict:
    ram_used, ram_total, gpu_util, power_w = [], [], [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        ram = RAM_RE.search(line)
        if ram:
            ram_used.append(float(ram.group(1)))
            ram_total.append(float(ram.group(2)))
        gpu = GPU_RE.search(line)
        if gpu:
            gpu_util.append(float(gpu.group(1)))
        power = POWER_RE.search(line)
        if power:
            value = float(power.group(1))
            power_w.append(value / 1000.0 if power.group(2) == "mW" else value)

    def summary(values: list[float]) -> dict | None:
        if not values:
            return None
        return {
            "mean": statistics.fmean(values),
            "max": max(values),
            "min": min(values),
            "samples": len(values),
        }

    return {
        "tegrastats_samples": len(ram_used),
        "ram_used_mb": summary(ram_used),
        "ram_total_mb": max(ram_total) if ram_total else None,
        "gpu_util_percent": summary(gpu_util),
        "input_power_watts": summary(power_w),
        "power_note": (
            "Input rail telemetry parsed from tegrastats; verify with an external "
            "power meter for wall-power/system-level claims."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine ONNX model-only, image-to-mask and tegrastats reports."
    )
    parser.add_argument("--tegrastats", required=True)
    parser.add_argument("--model-only", required=True)
    parser.add_argument("--image-to-mask", required=True)
    parser.add_argument("--out", default="results/jetson_benchmark_summary.json")
    args = parser.parse_args()

    result = {
        "device_monitoring": parse_tegrastats(args.tegrastats),
        "model_only": json.loads(Path(args.model_only).read_text()),
        "image_to_mask": json.loads(Path(args.image_to_mask).read_text()),
        "interpretation": (
            "Model-only times ONNX Runtime forward inference plus softmax/argmax. "
            "Image-to-mask adds disk image decode, resize, normalization and in-memory "
            "PNG encoding. Neither includes camera/transport, robot control or nozzle actuation."
        ),
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
