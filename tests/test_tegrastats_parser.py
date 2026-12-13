import re

from scripts.jetson.parse_tegrastats import parse_tegrastats


def test_parse_tegrastats_memory_gpu_and_power(tmp_path):
    log = tmp_path / "tegrastats.log"
    log.write_text(
        "RAM 2048/7620MB (lfb 100x4MB) GR3D_FREQ 45% VDD_IN 5600mW/5000mW\n"
        "RAM 2200/7620MB (lfb 90x4MB) GR3D_FREQ 70% VDD_IN 6400mW/5200mW\n"
    )
    result = parse_tegrastats(log)

    assert result["tegrastats_samples"] == 2
    assert result["ram_used_mb"]["mean"] == 2124
    assert result["ram_used_mb"]["max"] == 2200
    assert result["gpu_util_percent"]["max"] == 70
    assert result["input_power_watts"]["mean"] == 6.0


def test_parse_tegrastats_handles_missing_power_fields(tmp_path):
    log = tmp_path / "tegrastats.log"
    log.write_text("RAM 1024/7620MB GR3D_FREQ 0%\n")
    result = parse_tegrastats(log)

    assert result["ram_used_mb"]["mean"] == 1024
    assert result["input_power_watts"] is None
