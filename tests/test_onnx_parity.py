import numpy as np
import torch
from PIL import Image

from src.deployment.validate_onnx_parity import compare_image


class FakeModel(torch.nn.Module):
    def forward(self, inputs):
        batch, _, height, width = inputs.shape
        logits = torch.zeros((batch, 3, height, width), device=inputs.device)
        logits[:, 0] = 1.0
        logits[:, 2, 2:6, 2:6] = 4.0
        return logits


class FakeInput:
    name = "image"


class FakeOutput:
    name = "logits"


class MatchingFakeSession:
    def get_inputs(self):
        return [FakeInput()]

    def get_outputs(self):
        return [FakeOutput()]

    def run(self, output_names, inputs):
        batch = inputs["image"]
        logits = np.zeros((batch.shape[0], 3, batch.shape[2], batch.shape[3]), dtype=np.float32)
        logits[:, 0] = 1.0
        logits[:, 2, 2:6, 2:6] = 4.0
        return [logits]


def test_torch_onnx_parity_helper_reports_full_agreement(tmp_path):
    image_path = tmp_path / "field.png"
    Image.new("RGB", (16, 12), (100, 130, 70)).save(image_path)

    result = compare_image(
        FakeModel(),
        torch.device("cpu"),
        MatchingFakeSession(),
        image_path,
        image_size=8,
    )

    assert result["prediction_agreement_fraction"] == 1.0
    assert result["probability_max_absolute_difference"] < 1e-6
