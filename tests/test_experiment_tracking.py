import json

import torch

from src.training.experiment_tracking import append_event, sha256_file, write_run_metadata


def test_run_metadata_captures_manifest_hashes_and_environment(tmp_path):
    train_manifest = tmp_path / "train.csv"
    val_manifest = tmp_path / "val.csv"
    train_manifest.write_text("image_path,mask_path\na.png,a_mask.png\n")
    val_manifest.write_text("image_path,mask_path\nb.png,b_mask.png\n")

    metadata_path = write_run_metadata(
        tmp_path / "run",
        {"seed": 42, "image_size": 512},
        train_manifest,
        val_manifest,
        torch.device("cpu"),
    )
    metadata = json.loads(metadata_path.read_text())

    assert metadata["config"]["seed"] == 42
    assert metadata["data"]["train_manifest_sha256"] == sha256_file(train_manifest)
    assert metadata["data"]["validation_manifest_sha256"] == sha256_file(val_manifest)
    assert metadata["environment"]["cuda_available"] is False


def test_append_event_creates_jsonl(tmp_path):
    event_path = append_event(tmp_path / "run", "run_started", seed=42)
    event = json.loads(event_path.read_text().strip())

    assert event["event"] == "run_started"
    assert event["seed"] == 42
    assert "timestamp_utc" in event
