import numpy as np
from PIL import Image

from src.deployment.onnx_runtime import preprocess_image, run_onnx


def test_preprocess_matches_nchw_imagenet_contract(tmp_path):
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (32, 16), (255, 0, 0)).save(image_path)

    batch = preprocess_image(image_path, 24)

    assert batch.shape == (1, 3, 24, 24)
    assert batch.dtype == np.float32
    assert np.isfinite(batch).all()


def test_run_onnx_decodes_three_class_logits():
    class FakeInput:
        name = "image"

    class FakeOutput:
        name = "logits"

    class FakeSession:
        def get_inputs(self):
            return [FakeInput()]

        def get_outputs(self):
            return [FakeOutput()]

        def run(self, output_names, inputs):
            batch = inputs["image"]
            logits = np.zeros((batch.shape[0], 3, 4, 4), dtype=np.float32)
            logits[:, 2, :, :] = 3.0
            return [logits]

    sample = np.zeros((1, 3, 4, 4), dtype=np.float32)
    prediction, probabilities = run_onnx(FakeSession(), sample)

    assert prediction.shape == (1, 4, 4)
    assert np.all(prediction == 2)
    assert probabilities.shape == (1, 3, 4, 4)
