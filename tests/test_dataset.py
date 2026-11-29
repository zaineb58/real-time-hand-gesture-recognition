import numpy as np
import pandas as pd

from gesture_recognition.dataset import FEATURE_COLUMNS, split_by_session


def test_session_splits_are_disjoint_and_include_each_class() -> None:
    rows = []
    for session in range(3):
        for label in ("fist", "open_palm"):
            rows.append(
                {
                    **{column: float(index) for index, column in enumerate(FEATURE_COLUMNS)},
                    "label": label,
                    "session_id": f"session-{session}",
                }
            )
    frame = pd.DataFrame(rows)
    splits = split_by_session(frame, seed=7)
    sessions = {
        name: set(frame.iloc[index]["session_id"] for index in indices)
        for name, indices in splits.items()
    }
    assert sessions["train"].isdisjoint(sessions["validation"])
    assert sessions["train"].isdisjoint(sessions["test"])
    assert sessions["validation"].isdisjoint(sessions["test"])
    for indices in splits.values():
        assert set(frame.iloc[indices]["label"]) == {"fist", "open_palm"}
