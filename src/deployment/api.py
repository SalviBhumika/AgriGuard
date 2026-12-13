from __future__ import annotations

import base64
import io
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image, UnidentifiedImageError

from src.deployment.monitoring import RuntimeMonitor
from src.inference.predict import load_checkpoint, predict_image

logger = logging.getLogger("agriguard.api")
MODEL = None
CK = None
DEVICE = None
MODEL_LOCK = threading.Lock()
MAX_UPLOAD_BYTES = int(os.getenv("AGRIGUARD_MAX_UPLOAD_BYTES", str(12 * 1024 * 1024)))
MONITOR = RuntimeMonitor(
    os.getenv("AGRIGUARD_MONITOR_LOG", "runs/monitoring/inference.jsonl")
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, CK, DEVICE
    checkpoint_path = Path(
        os.getenv("AGRIGUARD_CHECKPOINT", "runs/main/best.pt")
    )
    if checkpoint_path.is_file():
        try:
            MODEL, CK, DEVICE = load_checkpoint(checkpoint_path)
            logger.info(json.dumps({
                "event": "model_loaded",
                "checkpoint": str(checkpoint_path.resolve()),
                "device": str(DEVICE),
                "architecture": CK.get("architecture"),
                "encoder": CK.get("encoder"),
            }))
        except Exception:
            logger.exception("Failed to load AgriGuard checkpoint")
            MODEL, CK, DEVICE = None, None, None
    else:
        logger.warning(
            "Checkpoint not found at %s; readiness will remain false",
            checkpoint_path,
        )
    yield
    MODEL, CK, DEVICE = None, None, None


app = FastAPI(
    title="AgriGuard Inference API",
    description="Three-class crop–weed semantic segmentation inference.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    """Backward-compatible health endpoint."""
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.get("/health/live")
def liveness():
    return {"status": "alive"}


@app.get("/health/ready")
def readiness():
    if MODEL is None:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": "model_checkpoint_not_loaded"},
        )
    return {"status": "ready", "device": str(DEVICE)}


@app.get("/metrics")
def metrics():
    """Prometheus text exposition for request and inference telemetry."""
    return Response(
        content=MONITOR.prometheus_text(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    MONITOR.record_request()
    if MODEL is None:
        MONITOR.record_error(reason="model_not_loaded")
        raise HTTPException(
            status_code=503,
            detail="Model checkpoint not loaded. Set AGRIGUARD_CHECKPOINT.",
        )

    payload = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not payload:
        MONITOR.record_error(reason="empty_upload")
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        MONITOR.record_error(reason="upload_too_large")
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the {MAX_UPLOAD_BYTES}-byte upload limit.",
        )

    try:
        with Image.open(io.BytesIO(payload)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(payload)) as opened:
            width, height = opened.size
            image = opened.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        MONITOR.record_error(reason="invalid_or_unsafe_image")
        raise HTTPException(
            status_code=400,
            detail="Upload a valid, supported image file.",
        )

    started = time.perf_counter()
    try:
        # Serialise access to the shared model instance, especially for GPU inference.
        with MODEL_LOCK:
            mask, probabilities = predict_image(image, MODEL, DEVICE, CK["image_size"])
    except Exception:
        MONITOR.record_error(reason="model_inference_failure")
        logger.exception("AgriGuard inference failed")
        raise HTTPException(
            status_code=500,
            detail="Inference failed. Check service logs.",
        )

    latency_ms = (time.perf_counter() - started) * 1000.0
    counts = {str(i): int((mask == i).sum()) for i in range(3)}
    total_pixels = max(int(mask.size), 1)
    weed_fraction = counts["2"] / total_pixels
    mean_confidence = float(np.max(probabilities, axis=0).mean())

    MONITOR.record_success(
        latency_ms=latency_ms,
        width=width,
        height=height,
        pixel_counts=counts,
        weed_fraction=weed_fraction,
        mean_confidence=mean_confidence,
    )

    output = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8)).save(output, format="PNG")
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return JSONResponse({
        "classes": {"0": "background", "1": "crop", "2": "weed"},
        "pixel_counts": counts,
        "weed_area_fraction": weed_fraction,
        "mean_max_probability": mean_confidence,
        "inference_latency_ms": latency_ms,
        "input_width": width,
        "input_height": height,
        "model": {
            "architecture": CK.get("architecture"),
            "encoder": CK.get("encoder"),
            "input_size": CK["image_size"],
            "device": str(DEVICE),
        },
        "mask_png_base64": encoded,
    })
