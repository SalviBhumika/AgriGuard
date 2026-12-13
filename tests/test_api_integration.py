import base64
import io

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

import src.deployment.api as api
from src.deployment.monitoring import RuntimeMonitor


class FakeSegmentationModel(torch.nn.Module):
    def forward(self, inputs):
        batch, _, height, width = inputs.shape
        logits = torch.zeros((batch, 3, height, width), device=inputs.device)
        logits[:, 0, :, :] = 1.0
        logits[:, 2, 2:6, 2:6] = 4.0
        return logits


def make_png():
    stream = io.BytesIO()
    Image.new("RGB", (16, 12), (80, 120, 50)).save(stream, format="PNG")
    return stream.getvalue()


def test_inference_api_predict_health_and_metrics(monkeypatch, tmp_path):
    monkeypatch.setenv("AGRIGUARD_CHECKPOINT", str(tmp_path / "missing.pt"))
    api.MONITOR = RuntimeMonitor(tmp_path / "monitor" / "events.jsonl")

    with TestClient(api.app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503

        api.MODEL = FakeSegmentationModel()
        api.CK = {
            "image_size": 8,
            "architecture": "fake_unet",
            "encoder": "fake_encoder",
        }
        api.DEVICE = torch.device("cpu")

        response = client.post(
            "/predict",
            files={"file": ("field.png", make_png(), "image/png")},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["classes"]["2"] == "weed"
        assert payload["pixel_counts"]["2"] > 0
        assert payload["model"]["device"] == "cpu"

        mask_bytes = base64.b64decode(payload["mask_png_base64"])
        mask = np.asarray(Image.open(io.BytesIO(mask_bytes)))
        assert mask.shape == (8, 8)
        assert set(np.unique(mask)).issubset({0, 1, 2})

        assert client.get("/health/ready").status_code == 200
        metrics = client.get("/metrics").text
        assert "agriguard_requests_total 1" in metrics
        assert "agriguard_inferences_succeeded_total 1" in metrics

        bad = client.post(
            "/predict",
            files={"file": ("not-image.txt", b"not an image", "text/plain")},
        )
        assert bad.status_code == 400
