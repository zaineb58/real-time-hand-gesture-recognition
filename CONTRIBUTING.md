# Contributing

1. Use Python 3.11+ and install `python -m pip install -e ".[dev]"`.
2. Keep webcam frames and collected landmarks local; do not commit personal recordings, downloaded model assets, or trained checkpoints.
3. Keep preprocessing identical between collection and inference; add a focused test when changing it.
4. Run `python -m pytest` before submitting changes.
5. Report measured evaluation results only with their data collection and split context. Never use test samples to tune model settings.

For a gesture-label change, update the collection defaults in `src/gesture_recognition/labels.py` and document the capture key mapping.
