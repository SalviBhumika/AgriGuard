import json

from src.deployment.monitoring import RuntimeMonitor


def test_runtime_monitor_records_success_and_error(tmp_path):
    log_path = tmp_path / "monitor" / "inference.jsonl"
    monitor = RuntimeMonitor(log_path)
    monitor.record_request()
    monitor.record_success(
        latency_ms=12.5,
        width=640,
        height=480,
        pixel_counts={"0": 100, "1": 20, "2": 5},
        weed_fraction=5 / 125,
        mean_confidence=0.91,
    )
    monitor.record_request()
    monitor.record_error(reason="invalid image")

    snapshot = monitor.snapshot()
    assert snapshot["requests_total"] == 2
    assert snapshot["inferences_succeeded_total"] == 1
    assert snapshot["inference_errors_total"] == 1
    assert snapshot["inference_latency_ms_mean"] == 12.5
    assert abs(snapshot["predicted_weed_fraction_mean"] - 0.04) < 1e-9

    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [event["event"] for event in events] == [
        "inference_success", "inference_error"
    ]
    assert "agriguard_requests_total 2" in monitor.prometheus_text()


def test_empty_runtime_monitor_has_zero_metrics():
    monitor = RuntimeMonitor()
    snapshot = monitor.snapshot()
    assert snapshot["requests_total"] == 0
    assert snapshot["inference_latency_ms_mean"] == 0.0
    assert snapshot["predicted_weed_fraction_mean"] == 0.0
