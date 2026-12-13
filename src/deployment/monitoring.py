from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class RuntimeMonitor:
    """Small dependency-free inference monitor with JSONL event logging."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path = Path(log_path) if log_path else None
        self._lock = threading.Lock()
        self._requests = 0
        self._successes = 0
        self._errors = 0
        self._total_latency_ms = 0.0
        self._last_latency_ms = 0.0
        self._weed_fraction_sum = 0.0
        self._weed_fraction_count = 0
        self._last_success_utc: str | None = None

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _append_event(self, event: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, sort_keys=True) + "\n")
        except OSError:
            logging.getLogger("agriguard.monitoring").exception(
                "Could not append inference event to %s", self.log_path
            )

    def record_request(self) -> None:
        with self._lock:
            self._requests += 1

    def record_success(
        self,
        *,
        latency_ms: float,
        width: int,
        height: int,
        pixel_counts: dict[str, int],
        weed_fraction: float,
        mean_confidence: float,
    ) -> None:
        timestamp = self._timestamp()
        with self._lock:
            self._successes += 1
            self._total_latency_ms += float(latency_ms)
            self._last_latency_ms = float(latency_ms)
            self._weed_fraction_sum += float(weed_fraction)
            self._weed_fraction_count += 1
            self._last_success_utc = timestamp
        self._append_event({
            "timestamp_utc": timestamp,
            "event": "inference_success",
            "latency_ms": float(latency_ms),
            "input_width": int(width),
            "input_height": int(height),
            "pixel_counts": {str(k): int(v) for k, v in pixel_counts.items()},
            "weed_fraction": float(weed_fraction),
            "mean_max_probability": float(mean_confidence),
        })

    def record_error(self, *, reason: str) -> None:
        timestamp = self._timestamp()
        with self._lock:
            self._errors += 1
        self._append_event({
            "timestamp_utc": timestamp,
            "event": "inference_error",
            "reason": str(reason)[:200],
        })

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            mean_latency = (
                self._total_latency_ms / self._successes
                if self._successes else 0.0
            )
            mean_weed_fraction = (
                self._weed_fraction_sum / self._weed_fraction_count
                if self._weed_fraction_count else 0.0
            )
            return {
                "requests_total": self._requests,
                "inferences_succeeded_total": self._successes,
                "inference_errors_total": self._errors,
                "inference_latency_ms_mean": mean_latency,
                "inference_latency_ms_last": self._last_latency_ms,
                "predicted_weed_fraction_mean": mean_weed_fraction,
                "last_success_utc": self._last_success_utc,
            }

    def prometheus_text(self) -> str:
        values = self.snapshot()
        return "\n".join([
            "# HELP agriguard_requests_total Total requests accepted by the inference endpoint.",
            "# TYPE agriguard_requests_total counter",
            f"agriguard_requests_total {values['requests_total']}",
            "# HELP agriguard_inferences_succeeded_total Successful model inferences.",
            "# TYPE agriguard_inferences_succeeded_total counter",
            f"agriguard_inferences_succeeded_total {values['inferences_succeeded_total']}",
            "# HELP agriguard_inference_errors_total Failed inference requests.",
            "# TYPE agriguard_inference_errors_total counter",
            f"agriguard_inference_errors_total {values['inference_errors_total']}",
            "# HELP agriguard_inference_latency_ms_mean Mean inference latency in milliseconds.",
            "# TYPE agriguard_inference_latency_ms_mean gauge",
            f"agriguard_inference_latency_ms_mean {values['inference_latency_ms_mean']}",
            "# HELP agriguard_inference_latency_ms_last Most recent inference latency in milliseconds.",
            "# TYPE agriguard_inference_latency_ms_last gauge",
            f"agriguard_inference_latency_ms_last {values['inference_latency_ms_last']}",
            "# HELP agriguard_predicted_weed_fraction_mean Mean predicted weed area fraction.",
            "# TYPE agriguard_predicted_weed_fraction_mean gauge",
            f"agriguard_predicted_weed_fraction_mean {values['predicted_weed_fraction_mean']}",
            "",
        ])
