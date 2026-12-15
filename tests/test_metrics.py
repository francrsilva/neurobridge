"""Tests for evaluation metrics.

Pure numpy — no PyTorch or GPU required.
"""
import numpy as np
import pytest

from neurobridge.evaluation.metrics import (
    balanced_accuracy,
    compute_all_metrics,
    expected_calibration_error,
    macro_f1,
    predictive_entropy,
    risk_coverage_curve,
)


def perfect_probs(n_classes=4, n=100):
    y = np.tile(np.arange(n_classes), n // n_classes + 1)[:n]
    p = np.zeros((n, n_classes))
    p[np.arange(n), y] = 1.0
    return y, p


def random_probs(n_classes=4, n=100, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, size=n)
    raw = rng.dirichlet(np.ones(n_classes), size=n)
    return y, raw


class TestBalancedAccuracy:
    def test_perfect_prediction(self):
        y, p = perfect_probs()
        assert balanced_accuracy(y, y) == pytest.approx(1.0)

    def test_chance_level_4class(self):
        n = 400
        y = np.tile(np.arange(4), 100)
        y_pred = np.zeros(n, dtype=int)  # always predict class 0
        bacc = balanced_accuracy(y, y_pred)
        assert bacc == pytest.approx(0.25)

    def test_imbalanced_classes(self):
        y = np.array([0] * 90 + [1] * 10)
        y_pred = np.zeros(100, dtype=int)  # always predict majority
        bacc = balanced_accuracy(y, y_pred)
        assert bacc == pytest.approx(0.5)  # recall(0)=1, recall(1)=0 → mean=0.5


class TestECE:
    def test_perfect_calibration(self):
        y, p = perfect_probs()
        ece = expected_calibration_error(y, p)
        assert ece == pytest.approx(0.0, abs=0.01)

    def test_ece_positive(self):
        y, p = random_probs()
        ece = expected_calibration_error(y, p)
        assert 0.0 <= ece <= 1.0

    def test_overconfident_has_positive_ece(self):
        rng = np.random.default_rng(0)
        n = 200
        y = rng.integers(0, 2, size=n)
        # Predict with 0.95 confidence but only 50% correct.
        p = np.full((n, 2), 0.05)
        p[np.arange(n), rng.integers(0, 2, size=n)] = 0.95
        ece = expected_calibration_error(y, p)
        assert ece > 0.1


class TestRiskCoverage:
    def _known_data(self):
        """10 samples: first 7 correct with descending high confidence,
        last 3 wrong with lower confidence (all > 0.5 so argmax is unambiguous).

        Sorted by confidence descending the order is exactly samples 0..9,
        so each coverage threshold selects a deterministic prefix.

        Expected accuracies:
          coverage=1.0 → 7/10  = 0.7
          coverage=0.9 → 7/9   ≈ 0.778
          coverage=0.8 → 7/8   = 0.875
          coverage=0.7 → 7/7   = 1.0
        """
        n = 10
        y_true = np.zeros(n, dtype=int)
        probs = np.zeros((n, 2))
        # Samples 0-6: predict class 0 correctly, confidences 0.95..0.65
        for i, conf in enumerate([0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65]):
            probs[i, 0] = conf
            probs[i, 1] = 1.0 - conf
        # Samples 7-9: predict class 1 wrongly, confidences 0.60, 0.56, 0.52
        # All > 0.5 so argmax is unambiguously class 1 (wrong).
        for i, conf in enumerate([0.60, 0.56, 0.52], start=7):
            probs[i, 1] = conf
            probs[i, 0] = 1.0 - conf
        return y_true, probs

    def test_full_coverage_matches_accuracy(self):
        y, p = random_probs()
        y_pred = p.argmax(axis=1)
        acc = (y_pred == y).mean()
        rc = risk_coverage_curve(y, p)
        assert rc[1.0] == pytest.approx(acc, abs=0.01)

    def test_exact_accuracy_values(self):
        """Verify numeric accuracy at each threshold against hand-computed values."""
        y, p = self._known_data()
        rc = risk_coverage_curve(y, p)
        assert rc[1.0] == pytest.approx(7 / 10, abs=1e-9)
        assert rc[0.9] == pytest.approx(7 / 9,  abs=1e-9)
        assert rc[0.8] == pytest.approx(7 / 8,  abs=1e-9)
        assert rc[0.7] == pytest.approx(7 / 7,  abs=1e-9)

    def test_selects_highest_confidence_samples(self):
        """At 50% coverage, only the 5 highest-confidence samples are evaluated.

        When those 5 are all wrong, partial-coverage accuracy < full-coverage,
        demonstrating that confidence ordering drives selection.
        """
        n = 10
        y_true = np.zeros(n, dtype=int)
        probs = np.zeros((n, 2))
        # First 5: wrong, high confidence (predict class 1)
        for i in range(5):
            probs[i, 1] = 0.95 - i * 0.02   # 0.95, 0.93, 0.91, 0.89, 0.87
            probs[i, 0] = 1.0 - probs[i, 1]
        # Last 5: correct, low confidence (predict class 0)
        for i in range(5, 10):
            probs[i, 0] = 0.55 + (i - 5) * 0.01  # 0.55..0.59
            probs[i, 1] = 1.0 - probs[i, 0]
        rc = risk_coverage_curve(y_true, probs, coverage_thresholds=[1.0, 0.5])
        # Full coverage: 5 correct of 10 → 0.5
        assert rc[1.0] == pytest.approx(0.5, abs=1e-9)
        # Half coverage: top-5 by confidence are all wrong → 0.0
        assert rc[0.5] == pytest.approx(0.0, abs=1e-9)

    def test_coverage_selects_correct_count(self):
        """k = round(n * threshold), so n=10 thresholds give k=10,9,8,7."""
        y, p = self._known_data()
        n = 10
        confidences = p.max(axis=1)
        order = np.argsort(-confidences)
        correct = (p.argmax(axis=1) == y)[order]
        for thresh, expected_k in [(1.0, 10), (0.9, 9), (0.8, 8), (0.7, 7)]:
            expected_acc = correct[:expected_k].mean()
            rc = risk_coverage_curve(y, p, coverage_thresholds=[thresh])
            assert rc[thresh] == pytest.approx(float(expected_acc), abs=1e-9)

    def test_perfect_predictions_all_coverages_100pct(self):
        y, p = perfect_probs()
        rc = risk_coverage_curve(y, p)
        for cov, acc in rc.items():
            assert acc == pytest.approx(1.0)


class TestPredictiveEntropy:
    def test_uniform_max_entropy(self):
        n_classes = 4
        p_uniform = np.full((10, n_classes), 1.0 / n_classes)
        entropy = predictive_entropy(p_uniform)
        expected = np.log(n_classes)
        np.testing.assert_allclose(entropy, expected, rtol=1e-5)

    def test_certain_zero_entropy(self):
        p_certain = np.zeros((10, 4))
        p_certain[:, 0] = 1.0
        entropy = predictive_entropy(p_certain)
        np.testing.assert_allclose(entropy, 0.0, atol=1e-4)

    def test_uncertain_higher_than_certain(self):
        y, p_uncertain = random_probs()
        y2, p_certain = perfect_probs()
        assert predictive_entropy(p_uncertain).mean() > predictive_entropy(p_certain).mean()


class TestMacroF1:
    def test_perfect_prediction(self):
        y = np.array([0, 0, 1, 1])
        assert macro_f1(y, y) == pytest.approx(1.0)

    def test_all_wrong_two_class(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        # Precision and recall = 0 for each class → F1 = 0.
        assert macro_f1(y_true, y_pred) == pytest.approx(0.0)

    def test_known_value(self):
        # y_true=[0,0,1,1], y_pred=[0,0,1,0]
        # Class 0: TP=2, FP=1 (idx 3), FN=0 → prec=2/3, rec=1.0 → F1=4/5
        # Class 1: TP=1, FP=0, FN=1 (idx 3) → prec=1.0, rec=0.5 → F1=2/3
        # Macro F1 = (4/5 + 2/3) / 2 = 11/15
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 0])
        expected = (4.0 / 5.0 + 2.0 / 3.0) / 2.0
        assert macro_f1(y_true, y_pred) == pytest.approx(expected, rel=1e-5)

    def test_four_class_perfect(self):
        y = np.array([0, 1, 2, 3] * 10)
        assert macro_f1(y, y) == pytest.approx(1.0)
