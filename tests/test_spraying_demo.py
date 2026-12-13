import numpy as np

from src.robotics.spraying_demo import build_action_visuals
from src.robotics.spraying_simulator import simulate_spraying


def test_spraying_simulator_excludes_crop_buffer_and_counts_actions():
    prediction = np.zeros((15, 15), dtype=np.uint8)
    prediction[7, 7] = 1
    prediction[7, 11] = 2
    probabilities = np.zeros((3, 15, 15), dtype=np.float32)
    probabilities[0] = 0.05
    probabilities[1] = 0.05
    probabilities[2] = 0.05
    probabilities[2, 7, 11] = 0.95
    probabilities[1, 7, 7] = 0.95

    result = simulate_spraying(
        prediction, probabilities, confidence=0.8, crop_buffer=2
    )
    assert result["spray_mask"][7, 11]
    assert not result["spray_mask"][7, 7]
    assert result["spray_pixels"] == int(result["spray_mask"].sum())
    assert result["no_spray_mask"].shape == prediction.shape


def test_action_visuals_apply_crop_buffer_precedence():
    prediction = np.zeros((4, 4), dtype=np.uint8)
    prediction[1, 1] = 1
    prediction[2, 2] = 2
    spray = np.zeros((4, 4), dtype=bool)
    spray[2, 2] = True
    crop_buffer = np.zeros((4, 4), dtype=bool)
    crop_buffer[1, 1] = True
    result = {
        "spray_mask": spray,
        "reinspect_mask": np.zeros((4, 4), dtype=bool),
        "crop_buffer_mask": crop_buffer,
    }
    rgb = np.full((4, 4, 3), 128, dtype=np.uint8)

    action, overlay = build_action_visuals(rgb, prediction, result)
    assert tuple(action[2, 2]) == (245, 55, 45)
    assert tuple(action[1, 1]) == (45, 145, 245)
    assert overlay.shape == rgb.shape
