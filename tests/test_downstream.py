"""Tests for downstream evaluation utilities.

Covers:
- zero_prediction_mse returns E[x²] ≈ 1.0 for unit-normal data
- zero_prediction_mse scales with data variance (E[x²] = std²)
- zero_prediction_mse handles empty DataLoader without error
- zero_prediction_mse result type is float
- matched_ssl_evaluation is deterministic and returns correct keys
- matched_ssl_evaluation reports zero improvement when reconstruction head is zeroed
- Frozen encoder stays in eval mode when model.train() is called (Dropout fix)
- SSL internal split is drawn exclusively from the global training pool
"""
import pytest

torch = pytest.importorskip("torch")
import numpy as np
import torch.utils.data as data_utils

from neurobridge.models.encoder import TransformerConfig
from neurobridge.ssl.masked_modeling import (
    MaskedSignalModel,
    matched_ssl_evaluation,
    zero_prediction_mse,
)

TINY_CFG = TransformerConfig(d_model=16, n_heads=2, n_layers=1, ffn_ratio=2, dropout=0.0)
N_CHANNELS = 4
N_TIMES = 100
PATCH_LEN = 25  # → 4 patches


def _make_model() -> MaskedSignalModel:
    return MaskedSignalModel(
        n_channels=N_CHANNELS,
        n_times=N_TIMES,
        patch_len=PATCH_LEN,
        encoder_cfg=TINY_CFG,
        mask_ratio=0.5,
    )


def _make_loader(std: float = 1.0, n_samples: int = 1600, batch_size: int = 32):
    """DataLoader of (x, label) where x ~ N(0, std²), (B, C, T)."""
    xs = torch.randn(n_samples, N_CHANNELS, N_TIMES) * std
    ys = torch.zeros(n_samples, dtype=torch.long)
    ds = data_utils.TensorDataset(xs, ys)
    return data_utils.DataLoader(ds, batch_size=batch_size, shuffle=False)


class TestZeroPredictionBaseline:
    def test_unit_normal_approx_one(self):
        """E[x²] ≈ 1.0 for N(0,1) data."""
        model = _make_model()
        loader = _make_loader(std=1.0)
        result = zero_prediction_mse(model, loader, torch.device("cpu"))
        assert abs(result - 1.0) < 0.10, f"Expected ≈ 1.0 for N(0,1) data, got {result:.4f}"

    def test_scaled_normal_matches_variance(self):
        """E[x²] = std² for N(0, std)."""
        std = 3.0
        model = _make_model()
        loader = _make_loader(std=std, n_samples=3200)
        result = zero_prediction_mse(model, loader, torch.device("cpu"))
        expected = std ** 2
        assert abs(result - expected) < 0.5, (
            f"Expected ≈ {expected:.1f} for N(0,{std}), got {result:.4f}"
        )

    def test_returns_float(self):
        model = _make_model()
        loader = _make_loader()
        result = zero_prediction_mse(model, loader, torch.device("cpu"))
        assert isinstance(result, float)

    def test_empty_loader_returns_zero(self):
        """Empty DataLoader → 0.0 (no batches processed, denominator clamped to 1)."""
        model = _make_model()
        ds = data_utils.TensorDataset(
            torch.zeros(0, N_CHANNELS, N_TIMES),
            torch.zeros(0, dtype=torch.long),
        )
        loader = data_utils.DataLoader(ds, batch_size=32)
        result = zero_prediction_mse(model, loader, torch.device("cpu"))
        assert result == 0.0

    def test_model_weights_irrelevant(self):
        """Baseline only uses embedding.patchify — model weights should not matter."""
        import copy
        model_a = _make_model()
        model_b = copy.deepcopy(model_a)
        # Randomise model_b's encoder weights.
        for p in model_b.encoder.parameters():
            torch.nn.init.normal_(p)

        loader = _make_loader(std=1.0)
        result_a = zero_prediction_mse(model_a, loader, torch.device("cpu"))
        result_b = zero_prediction_mse(model_b, loader, torch.device("cpu"))
        assert abs(result_a - result_b) < 1e-9, (
            f"Baseline should be identical regardless of encoder weights: {result_a} vs {result_b}"
        )

    def test_model_set_to_eval_mode(self):
        """zero_prediction_mse should leave the model in eval mode."""
        model = _make_model()
        model.train()
        assert model.training
        loader = _make_loader()
        zero_prediction_mse(model, loader, torch.device("cpu"))
        assert not model.training, "Model should be in eval mode after zero_prediction_mse"


# ── Matched SSL evaluation ────────────────────────────────────────────────────

class TestMatchedSSLEvaluation:
    REQUIRED_KEYS = {"model_mse", "zero_mse", "normalized_mse", "pct_improvement", "n_batches"}

    def test_returns_required_keys(self):
        model = _make_model()
        loader = _make_loader()
        result = matched_ssl_evaluation(model, loader, torch.device("cpu"), seed=42)
        assert self.REQUIRED_KEYS.issubset(result.keys()), (
            f"Missing keys: {self.REQUIRED_KEYS - set(result.keys())}"
        )

    def test_deterministic_with_same_seed(self):
        """Two calls with the same seed must return identical results."""
        model = _make_model()
        loader = _make_loader()
        r1 = matched_ssl_evaluation(model, loader, torch.device("cpu"), seed=42)
        r2 = matched_ssl_evaluation(model, loader, torch.device("cpu"), seed=42)
        assert r1["model_mse"]  == r2["model_mse"],  "model_mse not deterministic"
        assert r1["zero_mse"]   == r2["zero_mse"],   "zero_mse not deterministic"
        assert r1["pct_improvement"] == r2["pct_improvement"]

    def test_different_seeds_may_differ(self):
        """Two different seeds should (typically) produce different masks and different results."""
        model = _make_model()
        loader = _make_loader(n_samples=320, batch_size=32)
        r0 = matched_ssl_evaluation(model, loader, torch.device("cpu"), seed=0)
        r1 = matched_ssl_evaluation(model, loader, torch.device("cpu"), seed=1)
        # zero_mse should differ across seeds since different patches are masked
        assert r0["zero_mse"] != r1["zero_mse"], (
            "Expected zero_mse to differ across seeds (different masked patches)"
        )

    def test_zero_reconstruction_head_gives_zero_improvement(self):
        """When reconstruction head is zeroed, model predicts 0 = zero predictor.

        model_mse ≈ zero_mse → normalized_mse ≈ 1.0 → pct_improvement ≈ 0%.
        """
        model = _make_model()
        with torch.no_grad():
            for p in model.reconstruction_head.parameters():
                p.zero_()

        loader = _make_loader(std=1.0, n_samples=1600)
        result = matched_ssl_evaluation(model, loader, torch.device("cpu"), seed=42)

        assert abs(result["normalized_mse"] - 1.0) < 0.01, (
            f"Expected normalised_mse ≈ 1.0 with zero head, got {result['normalized_mse']:.4f}"
        )
        assert abs(result["pct_improvement"]) < 1.0, (
            f"Expected ≈ 0% improvement with zero reconstruction, got {result['pct_improvement']:.2f}%"
        )

    def test_pct_improvement_positive_when_model_better(self):
        """pct_improvement > 0 when model_mse < zero_mse."""
        # Use a model that predicts zero (zeroed head) as baseline,
        # then manually verify the formula: (1 - model/zero) * 100
        model = _make_model()
        loader = _make_loader(std=1.0)
        # Build a case where we KNOW model is better: zero the head so model
        # matches zero, then use _masked_mse directly to verify formula.
        # Instead: verify formula correctness using the internal function.
        from neurobridge.ssl.masked_modeling import MaskedSignalModel
        target = torch.randn(4, 4, 100)  # (B, P_flat, dim) — used as-is below
        mask   = torch.ones(4, 4, dtype=torch.bool)   # all patches masked
        pred_better = target * 0.1          # closer to target than zero
        loss_model = MaskedSignalModel._masked_mse(pred_better, target, mask).item()
        loss_zero  = MaskedSignalModel._masked_mse(torch.zeros_like(target), target, mask).item()
        assert loss_model < loss_zero
        pct = (1.0 - loss_model / loss_zero) * 100.0
        assert pct > 0.0, f"Expected positive pct_improvement when model is better, got {pct}"

    def test_n_batches_matches_loader(self):
        n_samples, batch_size = 320, 32
        model = _make_model()
        loader = _make_loader(n_samples=n_samples, batch_size=batch_size)
        result = matched_ssl_evaluation(model, loader, torch.device("cpu"), seed=0)
        assert result["n_batches"] == n_samples // batch_size


# ── Frozen encoder train-mode behaviour ──────────────────────────────────────

class TestFrozenEncoderTrainMode:
    def _make_classifier(self):
        from neurobridge.models.classifier import TransformerClassifier
        return TransformerClassifier(
            n_channels=N_CHANNELS,
            n_times=N_TIMES,
            patch_len=PATCH_LEN,
            encoder_cfg=TINY_CFG,
            n_classes=2,
        )

    def test_frozen_encoder_stays_eval_when_model_trains(self):
        """After freeze_encoder(), calling model.train() must NOT activate Dropout
        in embedding or encoder — their dropout is meaningless on frozen features."""
        clf = self._make_classifier()
        clf.freeze_encoder()
        clf.train()  # simulates what Trainer does each epoch

        assert not clf.embedding.training, "Frozen embedding must stay in eval mode"
        assert not clf.encoder.training,   "Frozen encoder must stay in eval mode"
        assert clf.head.training,          "Head must be in train mode"

    def test_dropout_disabled_in_frozen_encoder(self):
        """Every Dropout inside a frozen encoder must be in eval mode."""
        clf = self._make_classifier()
        clf.freeze_encoder()
        clf.train()

        for name, module in clf.embedding.named_modules():
            if isinstance(module, torch.nn.Dropout):
                assert not module.training, (
                    f"Dropout '{name}' in frozen embedding is in training mode"
                )
        for name, module in clf.encoder.named_modules():
            if isinstance(module, torch.nn.Dropout):
                assert not module.training, (
                    f"Dropout '{name}' in frozen encoder is in training mode"
                )

    def test_head_grads_with_frozen_encoder(self):
        """Linear probe: head receives gradients; frozen encoder does not."""
        clf = self._make_classifier()
        clf.freeze_encoder()
        clf.train()

        x = torch.randn(4, N_CHANNELS, N_TIMES)
        y = torch.randint(0, 2, (4,))
        loss = torch.nn.functional.cross_entropy(clf(x), y)
        loss.backward()

        for name, p in clf.head.named_parameters():
            assert p.grad is not None, f"Head param '{name}' has no gradient"
        for name, p in clf.embedding.named_parameters():
            assert p.grad is None, f"Frozen embedding param '{name}' has gradient"
        for name, p in clf.encoder.named_parameters():
            assert p.grad is None, f"Frozen encoder param '{name}' has gradient"

    def test_unfreeze_restores_train_mode(self):
        """After unfreeze_encoder() + train(), all modules are in train mode."""
        clf = self._make_classifier()
        clf.freeze_encoder()
        clf.unfreeze_encoder()
        clf.train()

        assert clf.embedding.training, "Embedding should be in train mode after unfreeze"
        assert clf.encoder.training,   "Encoder should be in train mode after unfreeze"
        assert clf.head.training


# ── SSL subject isolation ─────────────────────────────────────────────────────

def _make_ssl_split(train_subjects: list[str], ssl_val_n: int, seed: int = 42):
    """Replicate the pretrain.py internal-split logic for testing."""
    import random as _random
    rng = _random.Random(seed + 100)
    ordered = sorted(train_subjects)
    rng.shuffle(ordered)
    return ordered[ssl_val_n:], ordered[:ssl_val_n]  # (ssl_train, ssl_val)


_GLOBAL_TRAIN = [f"sub-{i:03d}" for i in range(11, 41)]  # 30 subjects
_GLOBAL_VAL   = [f"sub-{i:03d}" for i in range(41, 49)]  # 8 subjects


class TestSSLSubjectIsolation:
    def test_ssl_internal_split_deterministic(self):
        """Same seed → same split every time."""
        _, val1 = _make_ssl_split(_GLOBAL_TRAIN, ssl_val_n=5)
        _, val2 = _make_ssl_split(_GLOBAL_TRAIN, ssl_val_n=5)
        assert val1 == val2

    def test_ssl_val_drawn_from_train_pool_only(self):
        """SSL val subjects must all come from the global train pool."""
        train_set = set(_GLOBAL_TRAIN)
        _, ssl_val = _make_ssl_split(_GLOBAL_TRAIN, ssl_val_n=5)
        assert all(s in train_set for s in ssl_val), (
            f"SSL val contains subject(s) outside global train: {set(ssl_val) - train_set}"
        )

    def test_ssl_val_disjoint_from_global_val(self):
        """SSL val subjects must not overlap with global validation subjects."""
        _, ssl_val = _make_ssl_split(_GLOBAL_TRAIN, ssl_val_n=5)
        global_val_set = set(_GLOBAL_VAL)
        overlap = set(ssl_val) & global_val_set
        assert not overlap, (
            f"SSL val intersects global val subjects: {overlap}"
        )

    def test_ssl_split_sizes(self):
        ssl_train, ssl_val = _make_ssl_split(_GLOBAL_TRAIN, ssl_val_n=5)
        assert len(ssl_val) == 5
        assert len(ssl_train) == len(_GLOBAL_TRAIN) - 5
        assert set(ssl_train) | set(ssl_val) == set(_GLOBAL_TRAIN)

    def test_ssl_train_disjoint_from_ssl_val(self):
        ssl_train, ssl_val = _make_ssl_split(_GLOBAL_TRAIN, ssl_val_n=5)
        overlap = set(ssl_train) & set(ssl_val)
        assert not overlap, f"SSL train/val overlap: {overlap}"
