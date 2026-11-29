"""Evaluate trained models on the held-out, session-disjoint test partition."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from gesture_recognition.dataset import FEATURE_COLUMNS, load_landmark_csv
from gesture_recognition.model import load_mlp_checkpoint


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    dataset_path = Path(args.data)
    model_dir = Path(args.models)
    report_dir = Path(args.report)
    frame = load_landmark_csv(dataset_path)
    manifest_path = model_dir / "split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    indices = manifest["splits"]["test"]
    if not indices or max(indices) >= len(frame):
        raise ValueError("Saved test split does not match the dataset row count.")
    test = frame.iloc[indices]
    expected_classes = manifest["classes"]
    if sorted(frame["label"].unique().tolist()) != sorted(expected_classes):
        raise ValueError("Dataset labels differ from the labels in the model artifacts.")
    y_true = test["label"].to_numpy()
    x_test = test[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    report_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    forest_path = model_dir / "random_forest.joblib"
    if forest_path.is_file():
        artifact = joblib.load(forest_path)
        forest = artifact["model"]
        start = time.perf_counter()
        forest_predictions = np.asarray(artifact["classes"])[forest.predict(x_test)]
        forest_latency = (time.perf_counter() - start) * 1000 / len(x_test)
        results["random_forest"] = _metrics(
            "Random Forest", y_true, forest_predictions, expected_classes, forest_latency
        )
        _save_confusion_matrix(
            y_true, forest_predictions, expected_classes,
            report_dir / "random_forest_confusion_matrix.png",
            "Random Forest",
        )

    mlp_path = model_dir / "gesture_mlp.pt"
    if mlp_path.is_file():
        device = torch.device(
            "cuda" if args.device == "auto" and torch.cuda.is_available()
            else "cpu" if args.device == "auto"
            else args.device
        )
        model, classes = load_mlp_checkpoint(mlp_path, device)
        x_tensor = torch.from_numpy(x_test).to(device)
        with torch.inference_mode():
            model(x_tensor[:1])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            logits = model(x_tensor)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            mlp_latency = (time.perf_counter() - start) * 1000 / len(x_test)
            predictions = np.asarray(classes)[logits.argmax(dim=1).cpu().numpy()]
        results["pytorch_mlp"] = _metrics(
            "PyTorch MLP", y_true, predictions, classes, mlp_latency
        )
        _save_confusion_matrix(
            y_true, predictions, classes, report_dir / "mlp_confusion_matrix.png",
            "PyTorch MLP",
        )

    if not results:
        raise FileNotFoundError(f"No trained model files found in {model_dir}.")
    (report_dir / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    _write_report(results, report_dir / "evaluation.md")
    print(json.dumps(results, indent=2))
    return results


def _metrics(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    latency_ms: float,
) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "inference_latency_ms_per_sample": float(latency_ms),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, zero_division=0, output_dict=True
        ),
    }


def _save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    path: Path,
    title: str,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    figure, axis = plt.subplots(figsize=(max(6, len(labels)), max(5, len(labels) - 1)))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"{title} confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            axis.text(
                col, row, str(matrix[row, col]), ha="center", va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _write_report(results: dict[str, Any], path: Path) -> None:
    lines = [
        "# Held-out evaluation",
        "",
        "These metrics are generated from the saved test split; they are not training scores.",
        "",
        "| Model | Accuracy | Weighted precision | Weighted recall | Weighted F1 | Latency (ms/sample) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in results.values():
        lines.append(
            f"| {result['model']} | {result['accuracy']:.4f} | "
            f"{result['precision_weighted']:.4f} | {result['recall_weighted']:.4f} | "
            f"{result['f1_weighted']:.4f} | "
            f"{result['inference_latency_ms_per_sample']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/landmarks.csv"))
    parser.add_argument("--models", type=Path, default=Path("models/run"))
    parser.add_argument("--report", type=Path, default=Path("reports"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
