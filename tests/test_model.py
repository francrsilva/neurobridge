"""Smoke tests for model forward/backward passes.

Run with 2 gradient steps and a tiny model.
Requires PyTorch — skip on machines without it.
"""
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from neurobridge.models.embedding import PatchEmbedding
from neurobridge.models.encoder import EEGTransformerEncoder, TransformerConfig
from neurobridge.models.eegnet import EEGNet
from neurobridge.models.heads import ClassificationHead, ReconstructionHead
from neurobridge.ssl.masked_modeling import MaskedSignalModel, mask_eeg_patches


# Minimal config for fast CPU tests.
N_CHANNELS = 8
N_TIMES = 200   # 200 time points (2 s at 100 Hz; purely synthetic)
PATCH_LEN = 25  # 8 patches
BATCH = 4
N_CLASSES = 4

TINY_CFG = TransformerConfig(d_model=32, n_heads=2, n_layers=2, ffn_ratio=2, dropout=0.0)


class TestPatchEmbedding:
    def test_output_shape(self):
        emb = PatchEmbedding(N_CHANNELS, PATCH_LEN, 32, N_TIMES)
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        out = emb(x)
        n_patches = N_TIMES // PATCH_LEN
        assert out.shape == (BATCH, n_patches, 32)

    def test_patchify_shape(self):
        emb = PatchEmbedding(N_CHANNELS, PATCH_LEN, 32, N_TIMES)
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        patches = emb.patchify(x)
        n_patches = N_TIMES // PATCH_LEN
        assert patches.shape == (BATCH, n_patches, N_CHANNELS * PATCH_LEN)

    def test_n_times_not_divisible_raises(self):
        with pytest.raises(ValueError):
            PatchEmbedding(N_CHANNELS, 30, 32, N_TIMES)  # 200 % 30 != 0


class TestEncoder:
    def test_pooled_output_shape(self):
        enc = EEGTransformerEncoder(TINY_CFG)
        n_patches = N_TIMES // PATCH_LEN
        x = torch.randn(BATCH, n_patches, TINY_CFG.d_model)
        out = enc(x, pool=True)
        assert out.shape == (BATCH, TINY_CFG.d_model)

    def test_unpooled_output_shape(self):
        enc = EEGTransformerEncoder(TINY_CFG)
        n_patches = N_TIMES // PATCH_LEN
        x = torch.randn(BATCH, n_patches, TINY_CFG.d_model)
        out = enc(x, pool=False)
        assert out.shape == (BATCH, n_patches, TINY_CFG.d_model)

    def test_param_count_positive(self):
        enc = EEGTransformerEncoder(TINY_CFG)
        assert enc.param_count() > 0


class TestEEGNet:
    def test_output_shape(self):
        model = EEGNet(N_CHANNELS, N_TIMES, N_CLASSES, sfreq=100.0)
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        out = model(x)
        assert out.shape == (BATCH, N_CLASSES)

    def test_backward(self):
        model = EEGNet(N_CHANNELS, N_TIMES, N_CLASSES, sfreq=100.0)
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        logits = model(x)
        loss = logits.sum()
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None


class TestMaskedSignalModel:
    def setup_method(self):
        self.model = MaskedSignalModel(
            n_channels=N_CHANNELS,
            n_times=N_TIMES,
            patch_len=PATCH_LEN,
            encoder_cfg=TINY_CFG,
            mask_ratio=0.5,
        )

    def test_forward_loss_is_scalar(self):
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        loss, pred, mask = self.model(x)
        assert loss.shape == ()
        assert loss.item() > 0.0

    def test_pred_shape(self):
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        loss, pred, mask = self.model(x)
        n_patches = N_TIMES // PATCH_LEN
        assert pred.shape == (BATCH, n_patches, N_CHANNELS * PATCH_LEN)

    def test_mask_shape(self):
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        loss, pred, mask = self.model(x)
        n_patches = N_TIMES // PATCH_LEN
        assert mask.shape == (BATCH, n_patches)

    def test_backward(self):
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
        loss, _, _ = self.model(x)
        loss.backward()
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No gradient for {name}"

    def test_param_count(self):
        count = self.model.param_count()
        assert count > 0
        # Tiny config should stay well under 1M parameters.
        assert count < 1_000_000


class TestMaskGeneration:
    def test_mask_ratio_approx(self):
        mask = mask_eeg_patches(40, 0.65, batch_size=64, device=torch.device("cpu"))
        ratio = mask.float().mean().item()
        # Contiguous masking ≈ mask_ratio per sample.
        assert 0.5 < ratio < 0.8

    def test_mask_shape(self):
        mask = mask_eeg_patches(40, 0.65, batch_size=8, device=torch.device("cpu"))
        assert mask.shape == (8, 40)
        assert mask.dtype == torch.bool


class TestSmokeTraining:
    """Two gradient steps with a tiny model — verify no crashes."""

    def test_two_steps(self):
        import torch.optim as optim

        model = MaskedSignalModel(
            n_channels=N_CHANNELS,
            n_times=N_TIMES,
            patch_len=PATCH_LEN,
            encoder_cfg=TINY_CFG,
        )
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        for _ in range(2):
            x = torch.randn(BATCH, N_CHANNELS, N_TIMES)
            optimizer.zero_grad()
            loss, _, _ = model(x)
            loss.backward()
            optimizer.step()

        assert loss.item() > 0.0

    def test_checkpoint_roundtrip(self):
        import tempfile

        model = MaskedSignalModel(
            n_channels=N_CHANNELS,
            n_times=N_TIMES,
            patch_len=PATCH_LEN,
            encoder_cfg=TINY_CFG,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = f"{tmpdir}/model.pt"
            torch.save(model.state_dict(), ckpt_path)

            model2 = MaskedSignalModel(
                n_channels=N_CHANNELS,
                n_times=N_TIMES,
                patch_len=PATCH_LEN,
                encoder_cfg=TINY_CFG,
            )
            model2.load_state_dict(torch.load(ckpt_path, map_location="cpu"))

        # All parameters must be exactly restored.
        sd1, sd2 = model.state_dict(), model2.state_dict()
        assert set(sd1.keys()) == set(sd2.keys())
        for key in sd1:
            assert torch.equal(sd1[key], sd2[key]), f"Parameter mismatch after load: {key}"

        # Identical forward pass under controlled seed and eval mode.
        # eval() + same seed → same mask → deterministic outputs.
        model.eval()
        model2.eval()
        x = torch.randn(BATCH, N_CHANNELS, N_TIMES,
                        generator=torch.Generator().manual_seed(99))

        with torch.no_grad():
            torch.manual_seed(7)
            loss1, pred1, mask1 = model(x)
            torch.manual_seed(7)
            loss2, pred2, mask2 = model2(x)

        assert torch.equal(mask1, mask2), "Masks differ under same seed"
        assert torch.allclose(pred1, pred2, atol=1e-6), "Predictions differ after load"
        assert torch.allclose(loss1, loss2, atol=1e-6), "Loss differs after load"
