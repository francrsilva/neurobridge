"""Evaluation metrics for EEG classification.

All metrics work on numpy arrays or torch tensors. Outputs are plain Python
dicts for easy MLflow logging.

Metrics implemented:
- balanced_accuracy: class-frequency-weighted accuracy
- macro_f1: macro-averaged F1 score
- expected_calibration_error: ECE with configurable bins
- risk_coverage_curve: selective prediction at coverage thresholds
- predictive_entropy: Shannon entropy of softmax probabilities
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def balanced_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Balanced accuracy: mean per-class recall.

    Args:
        y_true: (N,) integer class labels.
        y_pred: (N,) integer predicted labels.

    Returns:
        Float in [0, 1].
    """
    classes = np.unique(y_true)
    per_class_recall = []
    for c in classes:
        mask = y_true == c
        if mask.sum() == 0:
            continue
        recall = (y_pred[mask] == c).mean()
        per_class_recall.append(recall)
    return float(np.mean(per_class_recall))


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error (ECE) with equal-width confidence bins.

    Args:
        y_true: (N,) integer class labels.
        probs:  (N, C) softmax probability estimates.
        n_bins: number of equal-width bins in [0, 1].

    Returns:
        ECE as a float in [0, 1]. Lower is better.
    """
    confidences = probs.max(axis=1)      # (N,) max-class probability
    predictions = probs.argmax(axis=1)   # (N,) predicted class
    correct = (predictions == y_true).astype(float)  # (N,)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidences > low) & (confidences <= high)
        n_in_bin = in_bin.sum()
        if n_in_bin == 0:
            continue
        avg_confidence = confidences[in_bin].mean()
        avg_accuracy = correct[in_bin].mean()
        ece += (n_in_bin / len(y_true)) * abs(avg_confidence - avg_accuracy)

    return float(ece)


def risk_coverage_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    coverage_thresholds: Sequence[float] = (1.0, 0.9, 0.8, 0.7),
) -> dict[float, float]:
    """Accuracy at each coverage threshold (selective prediction).

    Sort samples by max-class confidence (descending) and report accuracy
    for the top-k% most confident predictions.

    Args:
        y_true: (N,) integer labels.
        probs:  (N, C) softmax probabilities.
        coverage_thresholds: fractions of samples to include, e.g. [1.0, 0.9, 0.8, 0.7].

    Returns:
        dict mapping coverage fraction → accuracy at that coverage.
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == y_true)

    # Sort by confidence descending.
    order = np.argsort(-confidences)
    sorted_correct = correct[order]

    result: dict[float, float] = {}
    n = len(y_true)
    for thresh in sorted(coverage_thresholds, reverse=True):
        k = max(1, int(round(n * thresh)))
        result[thresh] = float(sorted_correct[:k].mean())

    return result


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Shannon entropy of the predictive distribution.

    Args:
        probs: (N, C) softmax probabilities.

    Returns:
        (N,) entropy values in nats. Higher = more uncertain.
    """
    # Clip to avoid log(0).
    probs = np.clip(probs, 1e-10, 1.0)
    return -np.sum(probs * np.log(probs), axis=1)


def macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Macro-averaged F1 score.

    Args:
        y_true: (N,) integer class labels.
        y_pred: (N,) integer predicted labels.

    Returns:
        Float in [0, 1].
    """
    classes = np.unique(y_true)
    f1_scores = []
    for c in classes:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = precision + recall
        f1_scores.append(2.0 * precision * recall / denom if denom > 0 else 0.0)
    return float(np.mean(f1_scores)) if f1_scores else 0.0


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    coverage_thresholds: Sequence[float] = (1.0, 0.9, 0.8, 0.7),
    n_ece_bins: int = 15,
) -> dict:
    """Convenience wrapper returning all metrics as a flat dict for MLflow."""
    bacc = balanced_accuracy(y_true, y_pred)
    f1 = macro_f1(y_true, y_pred)
    ece = expected_calibration_error(y_true, probs, n_bins=n_ece_bins)
    rc = risk_coverage_curve(y_true, probs, coverage_thresholds)
    entropy = predictive_entropy(probs)

    metrics = {
        "balanced_accuracy": bacc,
        "macro_f1": f1,
        "ece": ece,
        "mean_predictive_entropy": float(entropy.mean()),
        "std_predictive_entropy": float(entropy.std()),
    }
    for cov, acc in rc.items():
        metrics[f"accuracy_at_coverage_{int(cov*100)}pct"] = acc

    return metrics
