import numpy as np
import pytest

from scripts.evaluate_robustness import corrupt_rgb


@pytest.mark.parametrize(
    "condition",
    [
        "clean", "brightness_low", "brightness_high", "contrast_low",
        "shadow_diagonal", "gaussian_noise", "gaussian_blur", "occlusion_patch",
    ],
)
def test_corruption_preserves_image_shape_and_uint8(condition):
    image = np.full((40, 60, 3), 120, dtype=np.uint8)
    result = corrupt_rgb(image, condition, seed=17)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert result.min() >= 0
    assert result.max() <= 255


def test_corruption_is_deterministic_for_same_seed():
    image = np.full((32, 32, 3), 100, dtype=np.uint8)
    first = corrupt_rgb(image, "gaussian_noise", seed=23)
    second = corrupt_rgb(image, "gaussian_noise", seed=23)
    assert np.array_equal(first, second)


def test_unknown_corruption_fails_clearly():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Unknown corruption"):
        corrupt_rgb(image, "snowfall")
