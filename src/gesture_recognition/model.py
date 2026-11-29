"""Small fully connected PyTorch classifier for normalized hand landmarks."""

from pathlib import Path

import torch
from torch import nn

from gesture_recognition.landmarks import FEATURE_COUNT


class GestureMLP(nn.Module):
    """An MLP, not an image-based convolutional neural network."""

    def __init__(
        self,
        num_classes: int,
        input_size: int = FEATURE_COUNT,
        hidden_sizes: tuple[int, int] = (128, 64),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("The classifier requires at least two classes.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_sizes[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_sizes[1], num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def predict_probabilities(
    model: GestureMLP, features: torch.Tensor
) -> torch.Tensor:
    """Return softmax probabilities without changing the model's training mode."""
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        probabilities = torch.softmax(model(features), dim=-1)
    model.train(was_training)
    return probabilities


def load_mlp_checkpoint(
    path: str | Path, device: torch.device
) -> tuple[GestureMLP, list[str]]:
    """Load a saved MLP architecture and weights from a training checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    classes = checkpoint["classes"]
    model = GestureMLP(
        num_classes=len(classes),
        input_size=checkpoint["input_size"],
        hidden_sizes=tuple(checkpoint["hidden_sizes"]),
        dropout=checkpoint["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, classes
