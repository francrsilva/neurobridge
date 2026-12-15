"""Tests for SSL-specific components and downstream TransformerClassifier.

Covers only behaviour not already tested in test_model.py:
- Contiguous masking structure
- Masked-only loss computation
- Finite loss under random input
- TransformerClassifier forward shape
- SSL encoder loading into TransformerClassifier
- Linear probe: encoder frozen (gradients stay in head only)
- Fine-tune: all parameters receive gradients
- Split isolation: val ∩ train = ∅
"""
import tempfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from neurobridge.models.encoder import TransformerConfig
from neurobridge.ssl.masked_modeling import MaskedSignalModel, mask_eeg_patches

TINY_CFG = TransformerConfig(d_model=32, n_heads=2, n_layers=2, ffn_ratio=2, dropout=0.0)
N_CHANNELS = 8
N_TIMES = 200
PATCH_LEN = 25
BATCH = 4
N_CLASSES = 2


# ── Masking ───────────────────────────────────────────────────────────────────

class TestContiguousMasking:
    def test_masked_block_is_contiguous(self):
        mask = mask_eeg_patches(
            n_patches=40, mask_ratio=0.5, batch_size=8, device=torch.device("cpu")
        )
        for b in range(mask.shape[0]):
            row = mask[b]
            indices = row.nonzero(as_tuple=False).squeeze(-1).tolist()
            if not indices:
                continue
            # A contiguous block has consecutive indices.
            for i in range(len(indices) - 1):
                assert indices[i + 1] == indices[i] + 1, (
                    f"Mask for sample {b} is not contiguous: {indices}"
                )

    def test_mask_ratio_within_one_patch_of_target(self):
        n_patches = 40
        mask_ratio = 0.65
        mask = mask_eeg_patches(
            n_patches=n_patches, mask_ratio=mask_ratio, batch_size=32,
            device=torch.device("cpu"),
        )
        n_masked = mask.float().sum(dim=1)  # (B,)
        expected = round(mask_ratio * n_patches)
        # All samples should mask exactly `expected` patches.
        assert (n_masked == expected).all(), (
            f"Expected {expected} masked patches per sample, got {n_masked.tolist()}"
        )


# ── Loss computation ──────────────────────────────────────────────────────────

class TestMaskedLoss:
    def _make_model(self):
        return MaskedSignalModel(
            n_channels=N_CHANNELS,
            n_times=N_TIMES,
            patch_len=PATCH_LEN,
            encoder_cfg=TINY_CFG,
            mask_ratio=0.5,
        )

    def test_loss_finite(self):
        model = self._make_model()
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        loss, _, _ = model(x)
        assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"
        assert loss.item() > 0.0

    def test_all_masked_gives_nonzero_loss(self):
        model = self._make_model()
        n_patches = N_TIMES // PATCH_LEN
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        mask_all = torch.ones(BATCH, n_patches, dtype=torch.bool)
        loss, _, _ = model(x, mask=mask_all)
        assert loss.item() > 0.0

    def test_no_masked_gives_zero_loss(self):
        model = self._make_model()
        n_patches = N_TIMES // PATCH_LEN
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        mask_none = torch.zeros(BATCH, n_patches, dtype=torch.bool)
        loss, _, _ = model(x, mask=mask_none)
        # MSE over zero masked elements → 0 / clamp(0, min=1) = 0
        assert loss.item() == 0.0, f"Expected zero loss with no masked patches, got {loss.item()}"


# ── TransformerClassifier ────────────────────────────────────────────────────

class TestTransformerClassifier:
    def _make_classifier(self):
        from neurobridge.models.classifier import TransformerClassifier
        return TransformerClassifier(
            n_channels=N_CHANNELS,
            n_times=N_TIMES,
            patch_len=PATCH_LEN,
            encoder_cfg=TINY_CFG,
            n_classes=N_CLASSES,
        )

    def test_output_shape(self):
        model = self._make_classifier()
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        out = model(x)
        assert out.shape == (BATCH, N_CLASSES)

    def test_backward_scratch(self):
        model = self._make_classifier()
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        logits = model(x)
        loss = logits.sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No gradient for {name}"


class TestLinearProbe:
    def _setup(self, tmp_path: Path):
        from neurobridge.models.classifier import TransformerClassifier

        msm = MaskedSignalModel(
            n_channels=N_CHANNELS,
            n_times=N_TIMES,
            patch_len=PATCH_LEN,
            encoder_cfg=TINY_CFG,
        )
        ckpt_path = tmp_path / "ssl_best.pt"
        torch.save({"model_state": msm.state_dict()}, ckpt_path)

        clf = TransformerClassifier(
            n_channels=N_CHANNELS,
            n_times=N_TIMES,
            patch_len=PATCH_LEN,
            encoder_cfg=TINY_CFG,
            n_classes=N_CLASSES,
        )
        return clf, ckpt_path

    def test_ssl_encoder_loads(self, tmp_path):
        clf, ckpt_path = self._setup(tmp_path)
        clf.load_ssl_encoder(ckpt_path)
        # After loading, embedding and encoder weights must match the MSM.
        msm_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        clf_state = clf.state_dict()
        for k, v in msm_ckpt["model_state"].items():
            if k.startswith("embedding.") or k.startswith("encoder."):
                assert k in clf_state, f"Key {k} not found in classifier state"
                assert torch.equal(v, clf_state[k]), f"Weight mismatch after load: {k}"

    def test_frozen_encoder_no_grad(self, tmp_path):
        clf, ckpt_path = self._setup(tmp_path)
        clf.load_ssl_encoder(ckpt_path)
        clf.freeze_encoder()

        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        y = torch.randint(0, N_CLASSES, (BATCH,))
        logits = clf(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()

        for name, p in clf.named_parameters():
            if name.startswith("embedding.") or name.startswith("encoder."):
                assert p.grad is None, f"Frozen param should have no gradient: {name}"
            elif name.startswith("head."):
                assert p.grad is not None, f"Head param should have gradient: {name}"

    def test_unfrozen_encoder_all_grads(self, tmp_path):
        clf, ckpt_path = self._setup(tmp_path)
        clf.load_ssl_encoder(ckpt_path)
        # unfreeze_encoder is the default; confirm all params get gradients
        clf.unfreeze_encoder()

        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        y = torch.randint(0, N_CLASSES, (BATCH,))
        logits = clf(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()

        for name, p in clf.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Expected gradient for {name}"

    def test_downstream_checkpoint_roundtrip(self, tmp_path):
        from neurobridge.models.classifier import TransformerClassifier
        clf = TransformerClassifier(
            n_channels=N_CHANNELS,
            n_times=N_TIMES,
            patch_len=PATCH_LEN,
            encoder_cfg=TINY_CFG,
            n_classes=N_CLASSES,
        )

        ckpt = {
            "model_state": clf.state_dict(),
            "optimizer_state": {},
            "scheduler_state": None,
            "global_step": 5,
            "best_metric": 0.75,
        }
        save_path = tmp_path / "clf_best.pt"
        torch.save(ckpt, save_path)

        clf2 = TransformerClassifier(
            n_channels=N_CHANNELS,
            n_times=N_TIMES,
            patch_len=PATCH_LEN,
            encoder_cfg=TINY_CFG,
            n_classes=N_CLASSES,
        )
        loaded = torch.load(save_path, map_location="cpu", weights_only=True)
        clf2.load_state_dict(loaded["model_state"])

        sd1, sd2 = clf.state_dict(), clf2.state_dict()
        for k in sd1:
            assert torch.equal(sd1[k], sd2[k]), f"Mismatch after load: {k}"


# ── Split isolation ───────────────────────────────────────────────────────────

class TestSplitIsolation:
    def test_val_and_train_disjoint(self):
        from neurobridge.data.splits import SubjectSplits
        splits = SubjectSplits(
            train=[f"sub-{i:03d}" for i in range(11, 41)],
            val=[f"sub-{i:03d}" for i in range(41, 49)],
            test=[f"sub-{i:03d}" for i in range(49, 52)],
            fewshot=[f"sub-{i:03d}" for i in range(41, 46)],
            seed=42,
        )
        # validate() raises on overlap
        with pytest.raises(ValueError):
            splits.validate()

    def test_real_splits_no_overlap(self):
        """If the committed splits.json exists, verify isolation directly."""
        splits_path = Path("data/splits/subject_splits.json")
        if not splits_path.exists():
            pytest.skip("data/splits/subject_splits.json not present locally")

        from neurobridge.data.splits import load_splits
        splits = load_splits(splits_path)
        splits.validate()  # raises on any overlap

        train_set = set(splits.train)
        val_set = set(splits.val)
        test_set = set(splits.test)
        fewshot_set = set(splits.fewshot)

        assert not (train_set & val_set),     f"train ∩ val: {train_set & val_set}"
        assert not (train_set & test_set),    f"train ∩ test: {train_set & test_set}"
        assert not (train_set & fewshot_set), f"train ∩ fewshot: {train_set & fewshot_set}"
        assert not (val_set & test_set),      f"val ∩ test: {val_set & test_set}"
