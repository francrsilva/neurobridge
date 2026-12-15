"""Tests for WBCIC-SHU format-specific loaders.

Synthetic .mat files created with scipy.io.savemat; no real data required.
Tests cover the (C,T,N) → (N,C,T) transpose, 1-indexed label remapping,
and error cases.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

from neurobridge.data.loaders import (
    load_npy_epochs,
    load_subject_sessions,
    load_wbcic_mat,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _write_mat(path: Path, n_channels: int, n_times: int, n_trials: int,
               n_classes: int = 2, seed: int = 0) -> None:
    """Write a synthetic WBCIC-SHU style .mat file."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n_channels, n_times, n_trials)).astype(np.float64)
    labels = rng.integers(1, n_classes + 1, size=(n_trials,)).astype(np.float64)
    sio.savemat(str(path), {"data": data, "labels": labels})


# ── load_wbcic_mat ────────────────────────────────────────────────────────────

class TestLoadWbcicMat:
    def test_shape_transpose(self):
        """(C,T,N) in file → (N,C,T) returned."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub-001.mat"
            _write_mat(path, n_channels=58, n_times=1000, n_trials=120)
            epochs, labels = load_wbcic_mat(path)
        assert epochs.shape == (120, 58, 1000)

    def test_thesis_derivative_shape(self):
        """875 time points accepted without change."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub-001.mat"
            _write_mat(path, n_channels=58, n_times=875, n_trials=120)
            epochs, _ = load_wbcic_mat(path)
        assert epochs.shape == (120, 58, 875)

    def test_label_remapping_1indexed_to_0indexed(self):
        """1-indexed labels {1, 2} must be remapped to {0, 1}."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub-001.mat"
            _write_mat(path, n_channels=58, n_times=1000, n_trials=200, n_classes=2)
            _, labels = load_wbcic_mat(path)
        assert set(labels.tolist()).issubset({0, 1})
        assert labels.min() == 0

    def test_3class_label_remapping(self):
        """1-indexed labels {1, 2, 3} must remap to {0, 1, 2}."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub-002.mat"
            _write_mat(path, n_channels=58, n_times=1000, n_trials=300, n_classes=3)
            _, labels = load_wbcic_mat(path)
        assert set(labels.tolist()).issubset({0, 1, 2})

    def test_label_dtype_int64(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub-001.mat"
            _write_mat(path, n_channels=58, n_times=1000, n_trials=50)
            _, labels = load_wbcic_mat(path)
        assert labels.dtype == np.int64

    def test_epochs_dtype_float32(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub-001.mat"
            _write_mat(path, n_channels=58, n_times=1000, n_trials=50)
            epochs, _ = load_wbcic_mat(path)
        assert epochs.dtype == np.float32

    def test_trial_count_consistency(self):
        """epochs and labels must have the same trial count."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub-001.mat"
            _write_mat(path, n_channels=58, n_times=1000, n_trials=75)
            epochs, labels = load_wbcic_mat(path)
        assert epochs.shape[0] == labels.shape[0] == 75

    def test_missing_data_key_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.mat"
            sio.savemat(str(path), {"foo": np.zeros((3, 3))})
            with pytest.raises(KeyError, match="'data'"):
                load_wbcic_mat(path)

    def test_missing_labels_key_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.mat"
            sio.savemat(str(path), {"data": np.zeros((58, 1000, 10))})
            with pytest.raises(KeyError, match="'labels'"):
                load_wbcic_mat(path)

    def test_wrong_data_ndim_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.mat"
            sio.savemat(str(path), {
                "data": np.zeros((58, 1000)),   # 2D, not 3D
                "labels": np.ones(10),
            })
            with pytest.raises(ValueError, match="ndim"):
                load_wbcic_mat(path)

    def test_ambiguous_convention_raises(self):
        """No axis matches labels.size — must raise with 'Cannot determine'."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.mat"
            # shape (58, 1000, 10), labels.size=5: axis 0 (58) ≠ 5, axis 2 (10) ≠ 5.
            sio.savemat(str(path), {
                "data": np.zeros((58, 1000, 10)),
                "labels": np.ones(5),
            })
            with pytest.raises(ValueError, match="Cannot determine"):
                load_wbcic_mat(path)

    def test_unsupported_convention_raises(self):
        """Shape (T, C, N) where labels.size matches no trial axis — must raise."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.mat"
            # (1000, 200, 58) with labels.size=42: axis 0 (1000) ≠ 42, axis 2 (58) ≠ 42.
            sio.savemat(str(path), {
                "data": np.zeros((1000, 200, 58)),
                "labels": np.ones(42),
            })
            with pytest.raises(ValueError, match="Cannot determine"):
                load_wbcic_mat(path)

    @pytest.mark.parametrize("n_trials", [195, 199, 200])
    def test_variable_trial_counts(self, n_trials: int):
        """195, 199, and 200 trial counts — all three must load without error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub-001.mat"
            _write_mat(path, n_channels=58, n_times=1000, n_trials=n_trials)
            epochs, labels = load_wbcic_mat(path)
        assert epochs.shape == (n_trials, 58, 1000)
        assert labels.shape == (n_trials,)


class TestLoadWbcicMatNcT:
    """Tests for the (N, C, T) axis convention found in thesis-derived recordings.

    sub-011 has data.shape = (200, 58, 875): trials first, channels second, times last.
    load_wbcic_mat() must return the same canonical (N, C, T) regardless of input convention.
    """

    def _write_n_c_t_mat(self, path: Path, n_trials: int, n_channels: int,
                          n_times: int, n_classes: int = 2, seed: int = 42) -> None:
        """Write a .mat file in (N, C, T) axis order."""
        rng = np.random.default_rng(seed)
        data = rng.standard_normal((n_trials, n_channels, n_times)).astype(np.float64)
        labels = rng.integers(1, n_classes + 1, size=(n_trials,)).astype(np.float64)
        sio.savemat(str(path), {"data": data, "labels": labels})

    def test_n_c_t_output_shape(self):
        """(N,C,T) in file → canonical (N,C,T) output."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub-011.mat"
            self._write_n_c_t_mat(path, n_trials=200, n_channels=58, n_times=875)
            epochs, labels = load_wbcic_mat(path)
        assert epochs.shape == (200, 58, 875)
        assert labels.shape == (200,)

    def test_n_c_t_label_remap(self):
        """1-indexed labels in (N,C,T) files must still be remapped to 0-indexed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub-011.mat"
            self._write_n_c_t_mat(path, n_trials=200, n_channels=58, n_times=875)
            _, labels = load_wbcic_mat(path)
        assert set(labels.tolist()).issubset({0, 1})
        assert labels.dtype == np.int64

    def test_n_c_t_trial_label_alignment(self):
        """Trial i in epochs must correspond to label i — no row permutation."""
        n = 50
        rng = np.random.default_rng(7)
        # Build synthetic data where trial i has a known signal amplitude i+1.
        data = np.zeros((n, 58, 875), dtype=np.float64)
        for i in range(n):
            data[i] = float(i + 1)
        labels_raw = (rng.integers(1, 3, size=n)).astype(np.float64)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "alignment.mat"
            sio.savemat(str(path), {"data": data, "labels": labels_raw})
            epochs, labels = load_wbcic_mat(path)

        # epochs[i] should have mean ≈ i+1 (the synthetic amplitude).
        for i in range(n):
            assert abs(epochs[i].mean() - (i + 1)) < 1e-4, \
                f"Trial {i} mean {epochs[i].mean():.4f} ≠ expected {i + 1}"
        # Labels must match the remapped raw labels in original order.
        np.testing.assert_array_equal(labels, labels_raw.astype(np.int64) - 1)

    def test_both_conventions_same_values(self):
        """(C,T,N) and (N,C,T) files encoding the same data must produce identical epochs."""
        rng = np.random.default_rng(99)
        n_trials, n_ch, n_t = 100, 58, 875
        # Canonical data: (N, C, T)
        data_canonical = rng.standard_normal((n_trials, n_ch, n_t)).astype(np.float64)
        labels_raw = rng.integers(1, 3, size=n_trials).astype(np.float64)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Write as (N, C, T)
            path_nct = Path(tmpdir) / "n_c_t.mat"
            sio.savemat(str(path_nct), {"data": data_canonical, "labels": labels_raw})

            # Write same data transposed to (C, T, N)
            path_ctn = Path(tmpdir) / "c_t_n.mat"
            data_ctn = data_canonical.transpose(1, 2, 0)  # (N,C,T) → (C,T,N)
            sio.savemat(str(path_ctn), {"data": data_ctn, "labels": labels_raw})

            epochs_nct, labels_nct = load_wbcic_mat(path_nct)
            epochs_ctn, labels_ctn = load_wbcic_mat(path_ctn)

        np.testing.assert_array_equal(labels_nct, labels_ctn)
        np.testing.assert_allclose(epochs_nct, epochs_ctn, rtol=1e-5,
                                   err_msg="Same data in (N,C,T) and (C,T,N) must yield identical epochs")


# ── load_npy_epochs ───────────────────────────────────────────────────────────

class TestLoadNpyEpochs:
    def test_roundtrip(self):
        epochs = np.random.default_rng(0).standard_normal((50, 58, 1000)).astype(np.float32)
        labels = np.arange(50, dtype=np.int64) % 2

        with tempfile.TemporaryDirectory() as tmpdir:
            ep_path = Path(tmpdir) / "sub-001_epochs.npy"
            lb_path = Path(tmpdir) / "sub-001_labels.npy"
            np.save(str(ep_path), epochs)
            np.save(str(lb_path), labels)
            loaded_epochs, loaded_labels = load_npy_epochs(ep_path, lb_path)

        assert loaded_epochs.shape == (50, 58, 1000)
        assert loaded_labels.shape == (50,)
        np.testing.assert_allclose(loaded_epochs, epochs, rtol=1e-6)
        np.testing.assert_array_equal(loaded_labels, labels)

    def test_wrong_ndim_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ep_path = Path(tmpdir) / "epochs.npy"
            lb_path = Path(tmpdir) / "labels.npy"
            np.save(str(ep_path), np.zeros((58, 1000)))   # 2D
            np.save(str(lb_path), np.zeros(10, dtype=np.int64))
            with pytest.raises(ValueError):
                load_npy_epochs(ep_path, lb_path)


# ── load_subject_sessions ─────────────────────────────────────────────────────

class TestLoadSubjectSessions:
    def _write_sessions(self, tmpdir: Path, subject_id: str,
                        n_sessions: int = 3, n_channels: int = 58,
                        n_times: int = 1000, n_trials: int = 100) -> None:
        for i in range(1, n_sessions + 1):
            fname = f"{subject_id}_ses-{i:02d}_task-motorimagery_eeg.mat"
            _write_mat(tmpdir / fname, n_channels, n_times, n_trials)

    def test_concatenates_sessions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            self._write_sessions(tmpdir, "sub-001", n_sessions=3, n_trials=80)
            epochs, labels, session_indices = load_subject_sessions(
                tmpdir, "sub-001", file_format="mat"
            )
        assert epochs.shape[0] == 240   # 3 × 80
        assert labels.shape[0] == 240
        assert session_indices == [80, 160, 240]

    def test_session_indices_monotone(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            self._write_sessions(tmpdir, "sub-002", n_sessions=2, n_trials=60)
            _, _, session_indices = load_subject_sessions(
                tmpdir, "sub-002", file_format="mat"
            )
        assert session_indices == sorted(session_indices)
        assert session_indices[-1] == 120

    def test_missing_subject_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(FileNotFoundError):
                load_subject_sessions(tmpdir, "sub-999", file_format="mat")

    def test_n_sessions_limit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            self._write_sessions(tmpdir, "sub-003", n_sessions=3, n_trials=50)
            epochs, _, _ = load_subject_sessions(
                tmpdir, "sub-003", file_format="mat", n_sessions=2
            )
        assert epochs.shape[0] == 100   # only 2 sessions × 50 trials

    def test_filename_offset_folder_is_canonical(self):
        """WBCIC-SHU regression: sub-011 folder contains sub-012_* files.

        The loader must use the folder name as the subject ID and find all
        .mat files inside it, regardless of what the filenames say.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            sub_dir = tmpdir / "sub-011"
            sub_dir.mkdir()
            _write_mat(sub_dir / "sub-012_ses-01_task-motorimagery_eeg.mat",
                       n_channels=58, n_times=1000, n_trials=100)
            _write_mat(sub_dir / "sub-012_ses-02_task-motorimagery_eeg.mat",
                       n_channels=58, n_times=1000, n_trials=100)
            _write_mat(sub_dir / "sub-012_ses-03_task-motorimagery_eeg.mat",
                       n_channels=58, n_times=1000, n_trials=100)
            epochs, labels, session_indices = load_subject_sessions(
                tmpdir, "sub-011", file_format="mat"
            )
        assert epochs.shape == (300, 58, 1000)
        assert labels.shape == (300,)
        assert session_indices == [100, 200, 300]
