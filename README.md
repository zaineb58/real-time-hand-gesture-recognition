# Real-time Hand Gesture Recognition

A local webcam application that detects hand landmarks with MediaPipe Tasks and classifies them with either a trained PyTorch multilayer perceptron (MLP) or a Random Forest baseline. It does not upload camera frames. The neural network is a fully connected landmark classifier, **not a CNN**.

## What is included

- Interactive webcam landmark collection; only normalized numeric landmarks and labels are saved.
- Wrist-centered, scale-normalized 21-point XYZ features (63 values).
- Session-disjoint train, validation, and test splits.
- PyTorch MLP with dropout, Adam, early stopping, a best-validation checkpoint, and reproducible seeds.
- Random Forest baseline and held-out accuracy, weighted precision/recall/F1, confusion matrices, and inference latency.
- OpenCV live view with landmarks, gesture/confidence, FPS, inference latency, confidence threshold, and model cycling.
- Unit tests for preprocessing, session splitting, and MLP inference.

## Setup

Python 3.11 or newer is required. CPU operation is supported; a CUDA-enabled PyTorch install can be used where a compatible GPU is available.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

For GPU training, first install the PyTorch build that matches your CUDA setup using the [official PyTorch selector](https://pytorch.org/get-started/locally/), then install the remaining project dependencies.

MediaPipe Tasks uses a small local hand-landmarker model asset. Download it once (the camera and inference remain local):

```powershell
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -L "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -o "models\hand_landmarker.task"
```

Linux:

```bash
mkdir -p models
curl -L "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -o "models/hand_landmarker.task"
```

The downloaded asset is ignored by Git. It is an inference model, not a gesture classifier.

## Collect your own data

Run a separate collection session on each occasion so each run gets a distinct session ID:

```powershell
python app.py collect
```

Keys `1`–`5` select gesture labels in the supplied order; key `0` always selects No hand. Samples save every 0.3 seconds while a selected label matches the detected hand state. Press `q` or Escape to stop. If another camera is required, use `--camera 1`; customize the gesture labels with `--gestures` (keep the reserved `no_hand` label last), for example:

```powershell
python app.py collect --gestures wave pinch thumbs_up peace pointing no_hand
```

Collection appends to `data/landmarks.csv`. Each launched process creates one session ID, so collect every class during a run and repeat the run on separate recording occasions. Keep the CSV local; it is ignored by Git. No frames, names, or other identifying information are stored by this tool.

For a useful initial dataset, aim for **at least 3 distinct sessions and 100–200 samples per gesture per session**, with different hand positions, distances, lighting, and backgrounds. Include `no_hand` samples in each session. More sessions and participants improve the chance that the held-out results reflect real use. One person recording many consecutive frames is not a substitute for participant diversity.

The dataset columns `f00`–`f62` contain normalized landmarks; `label`, `session_id`, and `captured_at` contain the label, session grouping key, and capture time. Session IDs are used only for splitting and are not model input. Keep the recorded gestures balanced where practical.

## Train and evaluate

```powershell
python -m gesture_recognition.train --data data/landmarks.csv --output models/run --seed 42
python -m gesture_recognition.evaluate --data data/landmarks.csv --models models/run --report reports
```

Training requires each gesture to occur in at least three distinct sessions. It creates a group-disjoint approximately 60/20/20 train/validation/test split and fails with an explanation if it cannot put every class in all three splits. The split manifest is saved beside the checkpoints; evaluation reuses its exact test rows. Do not edit or reorder the CSV between training and evaluation. Train again after changing the data.

Training writes `models/run/gesture_mlp.pt`, `random_forest.joblib`, `split_manifest.json`, `training_history.csv`, and `training_curves.png`. Evaluation writes `reports/metrics.json`, `evaluation.md`, and confusion-matrix plots. Reports are generated from the held-out test partition. **No evaluation metrics are included in this repository yet:** there is no recorded sample dataset, and presenting invented or synthetic measurements would be misleading. Collect real samples and run the commands above to produce measured results.

Use `--device cpu` to force CPU training or evaluation, `--device cuda` to require CUDA, and `--device auto` (default) to select CUDA when available. Choose a deterministic seed with `--seed`.

## Run the webcam demo

```powershell
python app.py realtime --models models/run --threshold 0.65
```

The live window shows the predicted label, confidence, selected model, FPS, and model inference time. Press `m` to cycle through `.pt` MLP and `.joblib` Random Forest model files directly inside the selected model directory. Press `q` or Escape to close the window and webcam. Predictions below the confidence threshold display as `Unknown`. Adjust the threshold between `0` and `1` to trade off coverage and caution.

The webcam is opened locally by OpenCV and frames are processed locally by MediaPipe; neither is transmitted. Use `--camera 1` for a different camera index. An unopened camera or a missing landmark model is reported rather than silently ignored.

## Tests

```powershell
python -m pytest
```

The tests do not need a webcam or recorded data.

## Architecture

```mermaid
flowchart LR
    Cam[Webcam] --> CV[OpenCV capture and RGB conversion]
    CV --> MP[MediaPipe Tasks hand landmarker]
    MP --> Norm[Wrist-center and scale-normalize 21 XYZ points]
    Norm --> MLP[PyTorch MLP]
    Norm --> RF[Random Forest baseline]
    MLP --> UI[OpenCV overlay: label, confidence, FPS, latency]
    RF --> UI
    Collect[Collection mode] --> CSV[(Local landmark CSV with session IDs)]
    CSV --> Split[Group-disjoint train / validation / test]
    Split --> Train[MLP training with early stopping]
    Split --> Base[Random Forest baseline]
    Train --> Checkpoints[(Model checkpoints and training curves)]
    Base --> Checkpoints
    Checkpoints --> Eval[Held-out evaluation and confusion matrices]
```

## Limitations

- Landmark classification only distinguishes gestures represented in collected, labeled data. It is not a general-purpose gesture model, and confidence is not a calibrated probability of correctness.
- A session-based split reduces consecutive-frame leakage but does not guarantee generalization to unseen people unless participants are deliberately separated.
- A single hand is used by default. Landmark handedness is not included in the feature vector.
- No-hand input uses a reserved all-zero vector. Reliable no-hand output requires collected no-hand training examples.
- Lighting, occlusion, camera angle, and class imbalance can affect both detection and classification. The confidence threshold is a simple safeguard, not an uncertainty guarantee.
- The MediaPipe hand-landmarker asset must be obtained separately; it is not redistributed in this repository.

## Screenshots and demo recording

With the model asset, a trained checkpoint, and a camera available, launch the real-time demo and capture the application window using your operating system's screenshot tool. For a short demo, show each trained gesture, the confidence/FPS overlay, press `m` to change models (when both are present), and finish with `q`. Do not publish recordings that contain identifiable people without their consent.

## Repository layout

```text
app.py
src/gesture_recognition/
  data_collection.py
  dataset.py
  evaluate.py
  labels.py
  landmarks.py
  mediapipe_detector.py
  model.py
  realtime.py
  train.py
tests/
data/        # private local recordings (ignored)
models/      # downloaded detector asset and trained models (ignored)
reports/     # generated evaluation artifacts (ignored)
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for development notes and [LICENSE](LICENSE) for licensing.
