import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml" / "src"))

from metrics import (
    classification_report,
    expected_calibration_error,
    rejection_summary,
    softmax,
    top_k_accuracy,
)


def test_classification_report_macro_and_confusion():
    report = classification_report([0, 0, 1, 1, 2], [0, 1, 1, 1, 2], ["a", "b", "c"])
    assert report["accuracy"] == 0.8
    assert report["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    assert report["per_class"]["b"]["recall"] == 1.0
    assert 0 < report["macro_f1"] < 1


def test_topk_calibration_and_rejection():
    probs = [[0.8, 0.1, 0.1], [0.4, 0.35, 0.25], [0.1, 0.2, 0.7]]
    assert top_k_accuracy([0, 1, 2], probs, k=2) == 1.0
    assert expected_calibration_error([0, 1, 2], probs) >= 0
    summary = rejection_summary([0, 1, 2], probs, threshold=0.6, margin=0.1)
    assert summary["accepted"] == 2
    assert summary["accepted_accuracy"] == 1.0


def test_softmax_temperature():
    probs = softmax([2.0, 1.0, 0.0], temperature=2.0)
    assert abs(sum(probs) - 1.0) < 1e-9
    assert probs[0] > probs[1] > probs[2]
