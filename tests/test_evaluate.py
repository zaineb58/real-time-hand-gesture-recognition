import numpy as np

from gesture_recognition.evaluate import _metrics


def test_evaluation_metrics_report_weighted_scores_and_latency() -> None:
    result = _metrics(
        "test model",
        np.asarray(["fist", "fist", "peace", "peace"]),
        np.asarray(["fist", "peace", "peace", "peace"]),
        ["fist", "peace"],
        2.5,
    )
    assert result["accuracy"] == 0.75
    assert np.isclose(result["precision_weighted"], 5 / 6)
    assert result["recall_weighted"] == 0.75
    assert np.isclose(result["f1_weighted"], 11 / 15)
    assert result["inference_latency_ms_per_sample"] == 2.5
    assert "fist" in result["classification_report"]
