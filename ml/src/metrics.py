"""Classification metrics with no third-party dependencies.

The training/evaluation scripts use these functions so reports are identical
whether they are produced during training, offline evaluation, or in tests.
"""
from __future__ import annotations

import math
from collections.abc import Sequence


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> list[list[int]]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for truth, pred in zip(y_true, y_pred):
        if not (0 <= truth < num_classes and 0 <= pred < num_classes):
            raise ValueError(f"label out of range: true={truth}, pred={pred}")
        matrix[truth][pred] += 1
    return matrix


def classification_report(y_true: Sequence[int], y_pred: Sequence[int], labels: Sequence[str]) -> dict:
    """Per-class and macro precision/recall/F1 plus accuracy."""
    matrix = confusion_matrix(y_true, y_pred, len(labels))
    per_class = {}
    for idx, label in enumerate(labels):
        tp = matrix[idx][idx]
        fp = sum(matrix[row][idx] for row in range(len(labels))) - tp
        fn = sum(matrix[idx]) - tp
        support = sum(matrix[idx])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    total = len(y_true)
    correct = sum(matrix[i][i] for i in range(len(labels)))
    macro = {
        key: sum(per_class[label][key] for label in labels) / len(labels)
        for key in ("precision", "recall", "f1")
    }
    return {
        "accuracy": correct / total if total else 0.0,
        "macro_precision": macro["precision"],
        "macro_recall": macro["recall"],
        "macro_f1": macro["f1"],
        "per_class": per_class,
        "confusion_matrix": matrix,
        "labels": list(labels),
        "samples": total,
    }


def top_k_accuracy(y_true: Sequence[int], probabilities: Sequence[Sequence[float]], k: int = 3) -> float:
    if len(y_true) != len(probabilities):
        raise ValueError("y_true and probabilities must have the same length")
    if not y_true:
        return 0.0
    hits = 0
    for truth, probs in zip(y_true, probabilities):
        ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:k]
        hits += truth in ranked
    return hits / len(y_true)


def expected_calibration_error(
    y_true: Sequence[int],
    probabilities: Sequence[Sequence[float]],
    bins: int = 10,
) -> float:
    """ECE over the top-1 confidence; 0 is perfectly calibrated."""
    if len(y_true) != len(probabilities):
        raise ValueError("y_true and probabilities must have the same length")
    if not y_true:
        return 0.0
    bucket_count = [0] * bins
    bucket_correct = [0] * bins
    bucket_confidence = [0.0] * bins
    for truth, probs in zip(y_true, probabilities):
        pred = max(range(len(probs)), key=lambda i: probs[i])
        confidence = float(probs[pred])
        bucket = min(int(confidence * bins), bins - 1)
        bucket_count[bucket] += 1
        bucket_correct[bucket] += int(pred == truth)
        bucket_confidence[bucket] += confidence
    ece = 0.0
    for count, correct, confidence in zip(bucket_count, bucket_correct, bucket_confidence):
        if count:
            ece += (count / len(y_true)) * abs(correct / count - confidence / count)
    return ece


def rejection_summary(
    y_true: Sequence[int],
    probabilities: Sequence[Sequence[float]],
    threshold: float = 0.60,
    margin: float = 0.10,
) -> dict:
    """Coverage/accuracy when low-confidence or ambiguous samples are rejected."""
    if len(y_true) != len(probabilities):
        raise ValueError("y_true and probabilities must have the same length")
    accepted = 0
    accepted_correct = 0
    for truth, probs in zip(y_true, probabilities):
        ranked = sorted((float(p) for p in probs), reverse=True)
        top1 = ranked[0] if ranked else 0.0
        top2 = ranked[1] if len(ranked) > 1 else 0.0
        if top1 < threshold or (top1 - top2) < margin:
            continue
        accepted += 1
        pred = max(range(len(probs)), key=lambda i: probs[i])
        accepted_correct += int(pred == truth)
    total = len(y_true)
    return {
        "threshold": threshold,
        "margin": margin,
        "coverage": accepted / total if total else 0.0,
        "rejection_rate": 1 - accepted / total if total else 0.0,
        "accepted_accuracy": accepted_correct / accepted if accepted else 0.0,
        "accepted": accepted,
        "samples": total,
    }


def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = [float(x) / temperature for x in logits]
    peak = max(scaled) if scaled else 0.0
    exps = [math.exp(x - peak) for x in scaled]
    total = sum(exps)
    return [x / total for x in exps] if total else []
