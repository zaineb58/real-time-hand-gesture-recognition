"""Local MediaPipe Tasks hand landmark detector."""

from pathlib import Path
from typing import Any


class HandLandmarkDetector:
    """Owns a MediaPipe Tasks hand landmarker using a local model asset."""

    def __init__(self, model_asset: str | Path, max_hands: int = 1) -> None:
        asset = Path(model_asset)
        if not asset.is_file():
            raise FileNotFoundError(
                f"MediaPipe hand-landmarker model not found: {asset}. "
                "Download the model using the README setup instructions."
            )
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe Tasks is unavailable. Install the project requirements."
            ) from exc

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(asset)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
        )
        self._vision: Any = vision
        self._mp: Any = mp
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, rgb_frame: Any, timestamp_ms: int) -> Any:
        """Detect hands in an RGB uint8 frame."""
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb_frame
        )
        return self._landmarker.detect_for_video(image, timestamp_ms)

    def close(self) -> None:
        self._landmarker.close()
