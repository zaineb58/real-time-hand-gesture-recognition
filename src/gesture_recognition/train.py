"""Train the Random Forest baseline and PyTorch MLP from collected CSV samples."""

import argparse
import random
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gesture_recognition.dataset import (
    FEATURE_COLUMNS,
    load_landmark_csv,
    save_split_manifest,
    split_by_session,
)
from gesture_recognition.model import GestureMLP


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for repeatable training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args: argparse.Namespace) -> Path:
    """Train both classifiers and save checkpoints, plots, and split metadata."""
    set_seed(args.seed)
    frame = load_landmark_csv(args.data)
    classes = sorted(frame["label"].unique().tolist())
    splits = split_by_session(frame, args.seed)
    save_dir = Path(args.output)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_split_manifest(splits, classes, save_dir / "split_manifest.json")

    features = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    class_to_index = {label: index for index, label in enumerate(classes)}
    targets = frame["label"].map(class_to_index).to_numpy(dtype=np.int64)
    train_idx = np.asarray(splits["train"])
    val_idx = np.asarray(splits["validation"])

    forest = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=args.seed, n_jobs=-1
    )
    forest.fit(features[train_idx], targets[train_idx])
    joblib.dump(
        {"model": forest, "classes": classes},
        save_dir / "random_forest.joblib",
    )

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    model = GestureMLP(num_classes=len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_function = nn.CrossEntropyLoss()
    train_data = TensorDataset(
        torch.from_numpy(features[train_idx]), torch.from_numpy(targets[train_idx])
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, generator=generator
    )
    x_val = torch.from_numpy(features[val_idx]).to(device)
    y_val = torch.from_numpy(targets[val_idx]).to(device)
    history: list[dict[str, float | int]] = []
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses: list[float] = []
        train_correct = 0
        train_count = 0
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = loss_function(logits, batch_targets)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
            train_correct += int((logits.argmax(dim=1) == batch_targets).sum().item())
            train_count += len(batch_targets)

        model.eval()
        with torch.inference_mode():
            val_logits = model(x_val)
            val_loss = float(loss_function(val_logits, y_val).item())
            val_accuracy = float((val_logits.argmax(dim=1) == y_val).float().mean().item())
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "train_accuracy": train_correct / train_count,
                "validation_loss": val_loss,
                "validation_accuracy": val_accuracy,
            }
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "input_size": len(FEATURE_COLUMNS),
            "hidden_sizes": [128, 64],
            "dropout": 0.25,
        },
        save_dir / "gesture_mlp.pt",
    )
    pd.DataFrame(history).to_csv(save_dir / "training_history.csv", index=False)
    _save_training_plot(pd.DataFrame(history), save_dir / "training_curves.png")
    print(f"Saved artifacts to {save_dir.resolve()}")
    print("Use `python -m gesture_recognition.evaluate` to evaluate both models.")
    return save_dir


def _save_training_plot(history: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="Train")
    axes[0].plot(history["epoch"], history["validation_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_accuracy"], label="Train")
    axes[1].plot(history["epoch"], history["validation_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/landmarks.csv"))
    parser.add_argument("--output", type=Path, default=Path("models/run"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
