"""Landmark normalization shared by collection and real-time inference."""

from collections.abc import Sequence

import numpy as np

LANDMARK_COUNT = 21
COORDINATE_COUNT = 3
FEATURE_COUNT = LANDMARK_COUNT * COORDINATE_COUNT


def normalize_landmarks(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Center 21 XYZ hand landmarks at the wrist and scale to unit radius.

    The resulting 63-element vector is translation- and scale-invariant.
    Landmark order and handedness are not changed.
    """
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (LANDMARK_COUNT, COORDINATE_COUNT):
        raise ValueError(
            f"Expected landmarks with shape (21, 3), got {points.shape}."
        )
    if not np.isfinite(points).all():
        raise ValueError("Landmarks must contain only finite coordinates.")

    centered = points - points[0]
    scale = float(np.linalg.norm(centered, axis=1).max())
    if scale <= np.finfo(np.float32).eps:
        raise ValueError("Landmarks have zero spatial extent.")
    return (centered / scale).reshape(FEATURE_COUNT)


def no_hand_landmarks() -> np.ndarray:
    """Return the reserved all-zero feature vector for a missing hand."""
    return np.zeros(FEATURE_COUNT, dtype=np.float32)
