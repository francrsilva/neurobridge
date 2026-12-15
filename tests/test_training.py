"""Integration tests for the supervised EEGNet training cycle.

Uses synthetic .npy files so no real data is required.
Requires PyTorch — skipped on machines without it.
"""
import tempfile
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from neurobridge.data.dataset import EEGDataset, build_dataloader
from neurobridge.models.eegnet import EEGNet
from neurobridge.training.trainer import Trainer, TrainerConfig


# Synthetic data dimensions — small enough for fast CPU execution.
N_CHANNELS = 8
N_TIMES = 200
N_CLASSES = 2
N_TRIALS = 40


def _make_synthetic_subjects(
    out_dir: Path,
    subject_ids: list[str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for sid in subject_ids:
        epochs = rng.standard_normal((N_TRIALS, N_CHANNELS, N_TIMES)).astype(np.float32)
        labels = rng.integers(0, N_CLASSES, size=N_TRIALS).astype(np.int64)
        np.save(str(out_dir / f"{sid}_epochs.npy"), epochs)
        np.save(str(out_dir / f"{sid}_labels.npy"), labels)


def _build_trainer(
    data_dir: Path,
    ckpt_dir: Path,
    *,
    max_epochs: int = 5,
    patience: int = 100,
) -> Trainer:
    subjects_train = ["s-001", "s-002"]
    subjects_val = ["s-003"]
    _make_synthetic_subjects(data_dir, subjects_train + subjects_val)

    train_ds = EEGDataset(data_dir, subjects_train)
    val_ds = EEGDataset(data_dir, subjects_val)
    train_loader = build_dataloader(train_ds, batch_size=16, shuffle=True, num_workers=0, drop_last=False)
    val_loader = build_dataloader(val_ds, batch_size=16, shuffle=False, num_workers=0, drop_last=False)

    model = EEGNet(
        n_channels=N_CHANNELS,
        n_times=N_TIMES,
        n_classes=N_CLASSES,
        sfreq=100.0,
        F1=4,
        D=2,
        F2=8,
        dropout=0.0,
    )
    cfg = TrainerConfig(
        max_epochs=max_epochs,
        patience=patience,
        monitor_metric="val_bacc",
        monitor_mode="max",
        track_bacc=True,
        checkpoint_dir=str(ckpt_dir),
        save_every_n_epochs=max_epochs + 1,
        use_amp=False,
        seed=42,
    )
    return Trainer(
        model=model,
        config=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        loss_fn=nn.CrossEntropyLoss(),
    )


class TestEEGNetTrainerIntegration:
    """End-to-end supervised training cycle with Trainer + EEGNet on synthetic data."""

    def test_fit_runs_all_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            trainer = _build_trainer(tmp / "data", tmp / "ckpt", max_epochs=5)
            history = trainer.fit()

        assert len(history["train_loss"]) == 5
        assert len(history["val_loss"]) == 5

    def test_fit_tracks_val_bacc(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            trainer = _build_trainer(tmp / "data", tmp / "ckpt", max_epochs=5)
            history = trainer.fit()

        assert "val_bacc" in history
        assert len(history["val_bacc"]) == 5
        assert all(0.0 <= v <= 1.0 for v in history["val_bacc"])

    def test_best_checkpoint_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            trainer = _build_trainer(tmp / "data", tmp / "ckpt", max_epochs=5)
            trainer.fit()
            # best.pt is saved on every improvement; first epoch always improves.
            assert (tmp / "ckpt" / "best.pt").exists()

    def test_checkpoint_restores_exact_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ckpt_dir = tmp / "ckpt"
            trainer = _build_trainer(tmp / "data", ckpt_dir, max_epochs=5)
            trainer.fit()

            best_ckpt = ckpt_dir / "best.pt"
            # Read what was persisted.
            saved_state = torch.load(best_ckpt, map_location="cpu", weights_only=True)["model_state"]
            expected = {k: v.clone() for k, v in saved_state.items()}

            # Corrupt current model weights.
            with torch.no_grad():
                for p in trainer.model.parameters():
                    p.fill_(0.0)

            # Restore from checkpoint.
            trainer.load_checkpoint(best_ckpt)

            restored = trainer.model.state_dict()
            assert set(restored.keys()) == set(expected.keys())
            for key in expected:
                assert torch.equal(
                    expected[key], restored[key].cpu()
                ), f"Weight mismatch after checkpoint restore: {key}"
