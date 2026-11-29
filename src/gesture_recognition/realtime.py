"""Real-time local webcam inference with selectable trained models."""

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import torch

from gesture_recognition.labels import display_label
from gesture_recognition.landmarks import no_hand_landmarks, normalize_landmarks
from gesture_recognition.mediapipe_detector import HandLandmarkDetector
from gesture_recognition.model import load_mlp_checkpoint


def _load_available_models(directory: Path, device: torch.device) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.pt")):
        model, classes = load_mlp_checkpoint(path, device)
        models.append({"name": path.stem, "model": model, "classes": classes, "kind": "mlp"})
    for path in sorted(directory.glob("*.joblib")):
        artifact = joblib.load(path)
        models.append(
            {
                "name": path.stem,
                "model": artifact["model"],
                "classes": artifact["classes"],
                "kind": "forest",
            }
        )
    return models


def _probabilities(model_info: dict[str, Any], features: np.ndarray, device: torch.device) -> np.ndarray:
    model = model_info["model"]
    if model_info["kind"] == "mlp":
        with torch.inference_mode():
            return torch.softmax(
                model(torch.from_numpy(features).unsqueeze(0).to(device)), dim=1
            )[0].cpu().numpy()
    return model.predict_proba(features.reshape(1, -1))[0]


def run(args: argparse.Namespace) -> None:
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("The confidence threshold must be between 0 and 1.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    models = _load_available_models(args.models, device)
    if not models:
        raise FileNotFoundError(
            f"No .pt or .joblib model checkpoints found in {args.models}."
        )
    active_model_index = 0
    detector = None
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open webcam {args.camera}. Check permissions or try --camera 1."
        )

    frame_times: list[float] = []
    previous_timestamp_ms = -1
    try:
        detector = HandLandmarkDetector(args.model_asset)
        while True:
            frame_start = time.perf_counter()
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Webcam stopped returning frames.")
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp_ms = max(int(time.monotonic() * 1000), previous_timestamp_ms + 1)
            previous_timestamp_ms = timestamp_ms
            result = detector.detect(rgb, timestamp_ms)
            has_hand = bool(result.hand_landmarks)
            features = no_hand_landmarks()
            if has_hand:
                points = result.hand_landmarks[0]
                _draw_hand(frame, points)
                features = normalize_landmarks(
                    [(point.x, point.y, point.z) for point in points]
                )

            inference_start = time.perf_counter()
            model_info = models[active_model_index]
            probabilities = _probabilities(model_info, features, device)
            inference_ms = (time.perf_counter() - inference_start) * 1000
            best_index = int(np.argmax(probabilities))
            confidence = float(probabilities[best_index])
            label = (
                model_info["classes"][best_index]
                if confidence >= args.threshold
                else "unknown"
            )
            frame_times.append(time.perf_counter() - frame_start)
            if len(frame_times) > 30:
                frame_times.pop(0)
            fps = 1.0 / (sum(frame_times) / len(frame_times))

            cv2.putText(
                frame,
                f"{display_label(label)} ({confidence:.1%})",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (40, 220, 40) if label != "unknown" else (0, 165, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Model: {model_info['name']} [M]  FPS: {fps:.1f}  "
                f"Inference: {inference_ms:.1f} ms",
                (12, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (245, 245, 245),
                1,
            )
            cv2.putText(
                frame, "Q or Esc: quit | M: next model",
                (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1,
            )
            cv2.imshow("Real-time hand gesture recognition", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m") and len(models) > 1:
                active_model_index = (active_model_index + 1) % len(models)
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if detector is not None:
            detector.close()


def _draw_hand(frame: np.ndarray, points: list) -> None:
    height, width = frame.shape[:2]
    connections = (
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
        (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
    )
    coords = [(int(point.x * width), int(point.y * height)) for point in points]
    for start, end in connections:
        cv2.line(frame, coords[start], coords[end], (255, 180, 0), 2)
    for coordinate in coords:
        cv2.circle(frame, coordinate, 4, (0, 255, 0), -1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--models", type=Path, default=Path("models/run"))
    parser.add_argument(
        "--model-asset", type=Path, default=Path("models/hand_landmarker.task")
    )
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
