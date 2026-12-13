from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def resolve_image_size(model_path: str | Path, requested_size: int | None = None) -> int:
    """Read the export sidecar by default; explicit CLI values take precedence."""
    if requested_size is not None:
        if int(requested_size) < 1:
            raise ValueError("image_size must be a positive integer")
        return int(requested_size)
    sidecar = Path(str(model_path) + ".json")
    if sidecar.is_file():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        size = int(metadata["image_size"])
        if size < 1:
            raise ValueError(f"Invalid image_size in {sidecar}")
        return size
    raise ValueError(
        "Image size was not provided and ONNX metadata sidecar was not found. "
        "Pass --image-size explicitly."
    )


def preprocess_image(image_path: str | Path, image_size: int) -> np.ndarray:
    """Match the PyTorch inference preprocessing; return float32 NCHW batch."""
    image = Image.open(image_path).convert("RGB")
    image = image.resize(
        (int(image_size), int(image_size)),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def create_onnx_session(
    model_path: str | Path,
    provider: str = "CPUExecutionProvider",
    num_threads: int = 0,
):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "ONNX Runtime is required. Install requirements-edge.txt."
        ) from exc

    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(
            f"Provider {provider!r} is unavailable. Available providers: {available}"
        )
    options = ort.SessionOptions()
    if num_threads > 0:
        options.intra_op_num_threads = int(num_threads)
        options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=[provider],
    )


def run_onnx(session, input_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    logits = session.run([output_name], {input_name: input_batch})[0]
    if logits.ndim != 4 or logits.shape[1] != 3:
        raise ValueError(f"Expected logits shaped [N,3,H,W], received {logits.shape}")
    probabilities = _softmax(logits, axis=1)
    prediction = probabilities.argmax(axis=1).astype(np.uint8)
    return prediction, probabilities


def _softmax(values: np.ndarray, axis: int) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=axis, keepdims=True)
