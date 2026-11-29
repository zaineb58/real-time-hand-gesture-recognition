"""CSV loading and recording-session-aware train/validation/test splits."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from gesture_recognition.landmarks import FEATURE_COUNT

FEATURE_COLUMNS = [f"f{i:02d}" for i in range(FEATURE_COUNT)]
REQUIRED_COLUMNS = FEATURE_COLUMNS + ["label", "session_id"]


def load_landmark_csv(path: str | Path) -> pd.DataFrame:
    """Read and validate a landmark dataset CSV."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Dataset contains no samples.")

    values = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Dataset features must contain only finite numbers.")
    if frame["label"].isna().any() or frame["session_id"].isna().any():
        raise ValueError("Dataset labels and session IDs cannot be empty.")
    frame = frame.copy()
    frame["label"] = frame["label"].astype(str)
    frame["session_id"] = frame["session_id"].astype(str)
    return frame.reset_index(drop=True)


def split_by_session(
    frame: pd.DataFrame, seed: int = 42
) -> dict[str, list[int]]:
    """Create group-disjoint splits, retrying until each split has every class."""
    labels = frame["label"].to_numpy()
    groups = frame["session_id"].to_numpy()
    classes = set(labels)
    if len(classes) < 2:
        raise ValueError("Training requires at least two gesture classes.")
    sessions_per_class = frame.groupby("label")["session_id"].nunique()
    insufficient = sessions_per_class[sessions_per_class < 3]
    if not insufficient.empty:
        labels_text = ", ".join(
            f"{label} ({count} session(s))"
            for label, count in insufficient.items()
        )
        raise ValueError(
            "Each gesture must appear in at least 3 distinct recording sessions "
            "for a leakage-resistant train/validation/test split. "
            f"Insufficient: {labels_text}"
        )

    for attempt in range(256):
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=seed + attempt
        )
        train_val, test = next(splitter.split(frame, labels, groups))
        inner = GroupShuffleSplit(
            n_splits=1, test_size=0.25, random_state=seed + attempt
        )
        train_local, val_local = next(
            inner.split(frame.iloc[train_val], labels[train_val], groups[train_val])
        )
        train = train_val[train_local]
        validation = train_val[val_local]
        partitions = {"train": train, "validation": validation, "test": test}
        if all(set(labels[idx]) == classes for idx in partitions.values()):
            return {name: idx.tolist() for name, idx in partitions.items()}

    raise ValueError(
        "Could not create session-disjoint splits containing every gesture in "
        "all three sets. Collect more recording sessions per gesture."
    )


def save_split_manifest(
    split_indices: dict[str, list[int]], classes: list[str], path: str | Path
) -> None:
    """Persist split row indices and class order used by a training run."""
    manifest: dict[str, Any] = {
        "classes": classes,
        "splits": split_indices,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
