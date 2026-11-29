import numpy as np
import pytest

from gesture_recognition.landmarks import (
    FEATURE_COUNT,
    no_hand_landmarks,
    normalize_landmarks,
)


def _sample_hand() -> np.ndarray:
    return np.asarray(
        [(index, index * 0.5, -index * 0.25) for index in range(21)],
        dtype=np.float32,
    )


def test_normalization_is_translation_and_scale_invariant() -> None:
    points = _sample_hand()
    first = normalize_landmarks(points)
    moved_and_scaled = normalize_landmarks(points * 4 + [8, -3, 1])
    assert first.shape == (FEATURE_COUNT,)
    np.testing.assert_allclose(first, moved_and_scaled, atol=1e-6)
    np.testing.assert_array_equal(first[:3], np.zeros(3, dtype=np.float32))


@pytest.mark.parametrize(
    "points",
    [
        np.zeros((20, 3), dtype=np.float32),
        np.full((21, 3), np.nan, dtype=np.float32),
        np.zeros((21, 3), dtype=np.float32),
    ],
)
def test_normalization_rejects_invalid_or_zero_extent_landmarks(
    points: np.ndarray,
) -> None:
    with pytest.raises(ValueError):
        normalize_landmarks(points)


def test_no_hand_vector_is_the_reserved_zero_vector() -> None:
    result = no_hand_landmarks()
    assert result.shape == (FEATURE_COUNT,)
    assert result.dtype == np.float32
    assert not result.any()
