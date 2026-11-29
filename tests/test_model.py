import torch

from gesture_recognition.landmarks import FEATURE_COUNT
from gesture_recognition.model import (
    GestureMLP,
    load_mlp_checkpoint,
    predict_probabilities,
)


def test_mlp_outputs_one_probability_distribution_per_sample() -> None:
    model = GestureMLP(num_classes=6)
    model.train()
    probabilities = predict_probabilities(
        model, torch.zeros((4, FEATURE_COUNT), dtype=torch.float32)
    )
    assert probabilities.shape == (4, 6)
    torch.testing.assert_close(
        probabilities.sum(dim=1), torch.ones(4), atol=1e-6, rtol=0
    )
    assert model.training


def test_mlp_checkpoint_round_trip(tmp_path) -> None:
    model = GestureMLP(num_classes=2)
    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": ["fist", "open_palm"],
            "input_size": FEATURE_COUNT,
            "hidden_sizes": [128, 64],
            "dropout": 0.25,
        },
        checkpoint_path,
    )
    restored, classes = load_mlp_checkpoint(checkpoint_path, torch.device("cpu"))
    assert classes == ["fist", "open_palm"]
    assert not restored.training
    assert restored(torch.zeros((1, FEATURE_COUNT))).shape == (1, 2)
