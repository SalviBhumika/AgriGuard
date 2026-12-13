from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch


def sha256_file(path: str | Path) -> str | None:
    file_path = Path(path)
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision() -> str | None:
    try:
        root = Path(__file__).resolve().parents[2]
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def write_run_metadata(
    output_dir: str | Path,
    config: dict[str, Any],
    train_manifest: str | Path,
    val_manifest: str | Path,
    device: torch.device,
) -> Path:
    """Persist provenance needed to reproduce and audit a training run."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": _git_revision(),
        "config": config,
        "data": {
            "train_manifest": str(Path(train_manifest).resolve()),
            "train_manifest_sha256": sha256_file(train_manifest),
            "validation_manifest": str(Path(val_manifest).resolve()),
            "validation_manifest_sha256": sha256_file(val_manifest),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "segmentation_models_pytorch": _package_version("segmentation-models-pytorch"),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        },
    }
    target = output / "run_metadata.json"
    target.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return target


def append_event(output_dir: str | Path, event: str, **fields: Any) -> Path:
    """Append a machine-readable lifecycle/epoch event to events.jsonl."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "events.jsonl"
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
    return target
