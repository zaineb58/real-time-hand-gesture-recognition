"""Gesture labels and their keyboard shortcuts."""

GESTURES = ("open_palm", "fist", "thumbs_up", "peace", "pointing", "no_hand")
GESTURE_KEYS = {
    "1": "open_palm",
    "2": "fist",
    "3": "thumbs_up",
    "4": "peace",
    "5": "pointing",
    "0": "no_hand",
}


def display_label(label: str) -> str:
    """Turn a stored label into a readable UI label."""
    return label.replace("_", " ").title()
