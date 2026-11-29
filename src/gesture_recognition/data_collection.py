"""Collect locally stored landmark samples from a webcam."""

import argparse
import csv
import time
import uuid
from pathlib import Path

import cv2

from gesture_recognition.dataset import FEATURE_COLUMNS
from gesture_recognition.labels import GESTURE_KEYS, GESTURES, display_label
from gesture_recognition.landmarks import no_hand_landmarks, normalize_landmarks
from gesture_recognition.mediapipe_detector import HandLandmarkDetector


def collect(args: argparse.Namespace) -> None:
    if not 2 <= len(args.gestures) <= len(GESTURE_KEYS):
        raise ValueError("Provide 2 to 6 gesture names, including no_hand last.")
    if args.gestures[-1] != "no_hand" or len(set(args.gestures)) != len(args.gestures):
        raise ValueError("Gesture names must be unique and include no_hand as the last label.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    session_id = str(uuid.uuid4())
    write_header = not output.exists() or output.stat().st_size == 0
    columns = FEATURE_COLUMNS + ["label", "session_id", "captured_at"]
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open webcam {args.camera}. Check permissions or try --camera 1."
        )

    detector = None
    try:
        detector = HandLandmarkDetector(args.model_asset)
        with output.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            if write_header:
                writer.writeheader()
            active_label: str | None = None
            saved_count = 0
            gesture_keys = [key for key in GESTURE_KEYS if key != "0"]
            key_to_label = dict(zip(gesture_keys, args.gestures[:-1]))
            key_to_label["0"] = "no_hand"
            previous_timestamp_ms = -1
            last_capture = 0.0
            print(
                "Choose a label with 1-5 or 0 (no hand); samples save automatically. "
                "Press q or Esc to stop."
            )
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Webcam stopped returning frames.")
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp_ms = max(
                    int(time.monotonic() * 1000), previous_timestamp_ms + 1
                )
                previous_timestamp_ms = timestamp_ms
                result = detector.detect(rgb, timestamp_ms)
                has_hand = bool(result.hand_landmarks)
                if has_hand:
                    points = result.hand_landmarks[0]
                    _draw_landmarks(frame, points)
                    feature_row = normalize_landmarks(
                        [(point.x, point.y, point.z) for point in points]
                    )
                else:
                    feature_row = None

                now = time.monotonic()
                can_capture = (
                    active_label is not None
                    and now - last_capture >= args.interval
                    and ((active_label == "no_hand" and not has_hand)
                         or (active_label != "no_hand" and has_hand))
                )
                if can_capture:
                    sample = feature_row if feature_row is not None else no_hand_landmarks()
                    record = {
                        key: float(value)
                        for key, value in zip(FEATURE_COLUMNS, sample)
                    }
                    record.update(
                        label=active_label,
                        session_id=session_id,
                        captured_at=time.time(),
                    )
                    writer.writerow(record)
                    file.flush()
                    last_capture = now
                    saved_count += 1

                selected = display_label(active_label) if active_label else "Paused"
                cv2.putText(
                    frame,
                    f"Label: {selected} | saved this run: {saved_count}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (20, 220, 40),
                    2,
                )
                cv2.putText(
                    frame, "Keys 1-5: gesture | 0: no hand | Q: quit",
                    (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1,
                )
                cv2.imshow("Gesture data collection", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if chr(key) in key_to_label:
                    active_label = key_to_label[chr(key)]
                    print(f"Collecting {active_label}")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if detector is not None:
            detector.close()


def _draw_landmarks(frame: np.ndarray, points: list) -> None:
    height, width = frame.shape[:2]
    for point in points:
        cv2.circle(
            frame,
            (int(point.x * width), int(point.y * height)),
            4,
            (0, 255, 0),
            -1,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("data/landmarks.csv"))
    parser.add_argument(
        "--model-asset", type=Path, default=Path("models/hand_landmarker.task")
    )
    parser.add_argument("--interval", type=float, default=0.3)
    parser.add_argument(
        "--gestures",
        nargs="+",
        default=list(GESTURES),
        help="Gesture labels assigned to keys 1, 2, 3, 4, 5, 0 in that order.",
    )
    return parser


if __name__ == "__main__":
    collect(build_parser().parse_args())
