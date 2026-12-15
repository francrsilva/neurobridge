"""Tests for EEG preprocessing pipeline.

Synthetic signals; no real data required.
"""
import tempfile
from pathlib import Path

import numpy as np
import pytest

from neurobridge.data.preprocessing import EEGPreprocessor, PreprocessConfig


def synthetic_eeg(n_channels=22, duration_s=60, sfreq=250.0, seed=0):
    rng = np.random.default_rng(seed)
    n_times = int(duration_s * sfreq)
    return rng.standard_normal((n_channels, n_times)).astype(np.float32) * 20.0


CFG = PreprocessConfig(sfreq=250.0, epoch_len_s=4.0, l_freq=4.0, h_freq=40.0)


class TestBandpass:
    def test_output_shape_unchanged(self):
        signal = synthetic_eeg()
        proc = EEGPreprocessor(CFG)
        out = proc.bandpass(signal)
        assert out.shape == signal.shape

    def test_high_frequency_attenuated(self):
        """A 60 Hz tone should be strongly attenuated after bandpass(4–40 Hz)."""
        sfreq = 250.0
        t = np.arange(int(sfreq * 4)) / sfreq
        tone = np.sin(2 * np.pi * 60 * t).astype(np.float32)
        signal = tone[np.newaxis, :]  # (1, T)
        proc = EEGPreprocessor(CFG)
        out = proc.bandpass(signal)
        assert np.std(out) < np.std(signal) * 0.1


class TestEpoching:
    def test_epoch_count(self):
        signal = synthetic_eeg(duration_s=20.0)
        proc = EEGPreprocessor(CFG)
        epochs = proc.epoch(signal)
        # 20 s / 4 s = 5 epochs
        assert epochs.shape[0] == 5

    def test_epoch_shape(self):
        signal = synthetic_eeg(n_channels=22)
        proc = EEGPreprocessor(CFG)
        epochs = proc.epoch(signal)
        expected_samples = int(CFG.epoch_len_s * CFG.sfreq)
        assert epochs.shape == (epochs.shape[0], 22, expected_samples)

    def test_partial_last_epoch_dropped(self):
        """Duration 9 s with 4 s epochs: 2 complete epochs (8 s), 1 s dropped."""
        signal = synthetic_eeg(duration_s=9.0)
        proc = EEGPreprocessor(CFG)
        epochs = proc.epoch(signal)
        assert epochs.shape[0] == 2


class TestArtifactRejection:
    def test_clean_signal_mostly_kept(self):
        signal = synthetic_eeg()
        proc = EEGPreprocessor(CFG)
        epochs = proc.epoch(signal)
        clean, mask = proc.reject_artifacts(epochs)
        assert mask.mean() > 0.5  # most epochs survive

    def test_large_spike_rejected(self):
        signal = synthetic_eeg(n_channels=22, duration_s=8.0)
        proc = EEGPreprocessor(CFG)
        epochs = proc.epoch(signal)
        # Plant a 200 µV spike in the first epoch.
        epochs_copy = epochs.copy()
        epochs_copy[0, 0, 0] = 200.0
        clean, mask = proc.reject_artifacts(epochs_copy)
        assert not mask[0]  # first epoch must be rejected


class TestFitNormalize:
    def test_fit_then_normalize_zero_mean(self):
        signal = synthetic_eeg(n_channels=22, duration_s=60.0)
        proc = EEGPreprocessor(CFG)
        epochs = proc.epoch(signal)
        clean, _ = proc.reject_artifacts(epochs)
        proc.fit(clean)
        normalized = proc.normalize(clean)
        # Per-channel mean should be near zero on the training data.
        per_channel_mean = normalized.mean(axis=(0, 2))  # (C,)
        np.testing.assert_allclose(per_channel_mean, 0.0, atol=0.1)

    def test_normalize_without_fit_raises(self):
        proc = EEGPreprocessor(CFG)
        with pytest.raises(RuntimeError):
            proc.normalize(np.zeros((10, 22, 1000)))

    def test_fit_only_on_train_stats_differ_for_shifted_signal(self):
        rng = np.random.default_rng(0)
        train_signal = rng.standard_normal((22, 15000)).astype(np.float32) * 10.0
        test_signal = (rng.standard_normal((22, 5000)) * 10.0 + 50.0).astype(np.float32)

        proc = EEGPreprocessor(CFG)
        train_epochs = proc.epoch(train_signal)
        clean_train, _ = proc.reject_artifacts(train_epochs)
        proc.fit(clean_train)

        test_epochs = proc.epoch(test_signal)
        clean_test, _ = proc.reject_artifacts(test_epochs)
        normalized = proc.normalize(clean_test)
        # The test data has mean~50; after normalization the mean should be ~5 (not ~0)
        assert normalized.mean() > 2.0


class TestSerialization:
    def test_save_load_roundtrip(self):
        signal = synthetic_eeg()
        proc = EEGPreprocessor(CFG)
        epochs = proc.epoch(signal)
        clean, _ = proc.reject_artifacts(epochs)
        proc.fit(clean)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "preprocessor.json"
            proc.save(path)
            loaded = EEGPreprocessor.load(path)

        np.testing.assert_allclose(proc._channel_mean, loaded._channel_mean, rtol=1e-5)
        np.testing.assert_allclose(proc._channel_std, loaded._channel_std, rtol=1e-5)

    def test_save_unfitted_raises(self):
        proc = EEGPreprocessor(CFG)
        with pytest.raises(RuntimeError):
            with tempfile.TemporaryDirectory() as tmpdir:
                proc.save(Path(tmpdir) / "preprocessor.json")


class TestNormalizeOnly:
    """Tests for the already-preprocessed .mat path.

    Simulates how preprocess.py handles WBCIC-SHU files:
    skip bandpass/epoching, call fit() and normalize() on pre-formed (N,C,T) arrays.
    """

    def _make_epochs(self, n_trials=100, n_channels=58, n_times=1000, seed=1):
        rng = np.random.default_rng(seed)
        return (rng.standard_normal((n_trials, n_channels, n_times)) * 15.0).astype(np.float32)

    def test_fit_normalize_correct_shape(self):
        epochs = self._make_epochs()
        proc = EEGPreprocessor(CFG)
        proc.fit(epochs)
        normalized = proc.normalize(epochs)
        assert normalized.shape == epochs.shape

    def test_fit_normalize_zero_mean_unit_std(self):
        epochs = self._make_epochs(n_trials=200)
        proc = EEGPreprocessor(CFG)
        proc.fit(epochs)
        normalized = proc.normalize(epochs)
        per_channel_mean = normalized.mean(axis=(0, 2))
        per_channel_std = normalized.std(axis=(0, 2))
        np.testing.assert_allclose(per_channel_mean, 0.0, atol=0.1)
        np.testing.assert_allclose(per_channel_std, 1.0, atol=0.1)

    def test_fit_on_train_applied_to_test(self):
        rng = np.random.default_rng(42)
        # Train data: zero-mean
        train = (rng.standard_normal((100, 58, 1000)) * 10.0).astype(np.float32)
        # Test data: shifted by +30 µV
        test = (rng.standard_normal((20, 58, 1000)) * 10.0 + 30.0).astype(np.float32)

        proc = EEGPreprocessor(CFG)
        proc.fit(train)
        normalized_test = proc.normalize(test)
        # Normalized test mean should reflect the +30 µV offset (≈ +3 std units)
        assert normalized_test.mean() > 1.5

    def test_wbcic_channel_count_accepted(self):
        epochs = self._make_epochs(n_channels=58, n_times=1000)
        proc = EEGPreprocessor(CFG)
        proc.fit(epochs)
        out = proc.normalize(epochs)
        assert out.shape == (100, 58, 1000)

    def test_thesis_derivative_channel_count_accepted(self):
        """875 time points (3.5 s) should work without modification."""
        epochs = self._make_epochs(n_channels=58, n_times=875)
        proc = EEGPreprocessor(CFG)
        proc.fit(epochs)
        out = proc.normalize(epochs)
        assert out.shape == (100, 58, 875)

    def test_serialized_preprocessor_applied_to_new_data(self):
        train = self._make_epochs(n_trials=100)
        new_data = self._make_epochs(n_trials=20, seed=99)

        proc = EEGPreprocessor(CFG)
        proc.fit(train)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "preprocessor.json"
            proc.save(path)
            loaded = EEGPreprocessor.load(path)

        out_original = proc.normalize(new_data)
        out_loaded = loaded.normalize(new_data)
        np.testing.assert_allclose(out_original, out_loaded, rtol=1e-5)
