"""EEG preprocessing pipeline.

Fit only on training subjects. Serialize fitted state for reproducible
application to val/test. All parameters come from Hydra config.

Pipeline stages (in order):
1. Bandpass filter (configurable low/high cutoffs)
2. Epoch extraction (window + optional overlap)
3. Artifact rejection (amplitude threshold)
4. Per-channel z-score normalization (fit on train)

The normalization statistics are the only fitted state. Bandpass and epoch
parameters are deterministic given the config.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass
class PreprocessConfig:
    sfreq: float  # sampling frequency in Hz (must be confirmed from data)
    l_freq: float = 4.0   # bandpass low cutoff Hz
    h_freq: float = 40.0  # bandpass high cutoff Hz
    filter_order: int = 4
    epoch_len_s: float = 4.0      # epoch length in seconds
    epoch_overlap_s: float = 0.0  # overlap between consecutive epochs
    artifact_threshold_uv: float = 100.0  # per-channel amplitude rejection
    reject_flat_epochs: bool = True  # reject epochs with near-zero variance


class EEGPreprocessor:
    """Stateful preprocessor: fit on training data, transform all splits.

    The fitted state is just the channel-wise mean and std computed from
    training epochs. Everything else is stateless.
    """

    def __init__(self, config: PreprocessConfig) -> None:
        self.config = config
        self._channel_mean: Optional[np.ndarray] = None  # (C,)
        self._channel_std: Optional[np.ndarray] = None   # (C,)
        self._sos: Optional[np.ndarray] = None           # cached filter coeffs

    def _get_sos(self) -> np.ndarray:
        if self._sos is None:
            nyq = self.config.sfreq / 2.0
            self._sos = butter(
                self.config.filter_order,
                [self.config.l_freq / nyq, self.config.h_freq / nyq],
                btype="band",
                output="sos",
            )
        return self._sos

    def bandpass(self, signal: np.ndarray) -> np.ndarray:
        """Apply zero-phase bandpass filter. signal: (C, T)."""
        return sosfiltfilt(self._get_sos(), signal, axis=-1)

    def epoch(self, signal: np.ndarray) -> np.ndarray:
        """Slice a continuous (C, T) signal into (N, C, T_epoch) epochs.

        Epochs are non-overlapping by default. Partial final epoch is dropped.
        """
        c = self.config
        epoch_samples = int(c.epoch_len_s * c.sfreq)
        step_samples = int((c.epoch_len_s - c.epoch_overlap_s) * c.sfreq)
        if step_samples <= 0:
            raise ValueError("epoch_overlap_s must be less than epoch_len_s")

        n_channels, n_times = signal.shape
        starts = list(range(0, n_times - epoch_samples + 1, step_samples))
        if not starts:
            return np.empty((0, n_channels, epoch_samples), dtype=signal.dtype)

        epochs = np.stack([signal[:, s : s + epoch_samples] for s in starts])
        return epochs  # (N, C, T)

    def reject_artifacts(self, epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (clean_epochs, keep_mask). epochs: (N, C, T)."""
        threshold = self.config.artifact_threshold_uv
        peak_amplitude = np.max(np.abs(epochs), axis=(1, 2))  # (N,)
        keep = peak_amplitude <= threshold

        if self.config.reject_flat_epochs:
            var = np.var(epochs, axis=2)  # (N, C)
            not_flat = np.all(var > 1e-10, axis=1)  # (N,)
            keep = keep & not_flat

        return epochs[keep], keep

    def fit(self, epochs: np.ndarray) -> None:
        """Compute normalization statistics from training epochs. epochs: (N, C, T)."""
        if epochs.ndim != 3:
            raise ValueError(f"Expected shape (N, C, T), got {epochs.shape}")
        # Compute per-channel statistics across all training time points.
        flat = epochs.reshape(epochs.shape[0], epochs.shape[1], -1)  # (N, C, T)
        all_points = flat.transpose(1, 0, 2).reshape(epochs.shape[1], -1)  # (C, N*T)
        self._channel_mean = all_points.mean(axis=1)  # (C,)
        self._channel_std = all_points.std(axis=1).clip(min=1e-8)  # (C,) guard /0

    def normalize(self, epochs: np.ndarray) -> np.ndarray:
        """Apply fitted z-score normalization. epochs: (N, C, T)."""
        if self._channel_mean is None:
            raise RuntimeError("Call fit() before normalize().")
        mean = self._channel_mean[:, np.newaxis]  # (C, 1)
        std = self._channel_std[:, np.newaxis]
        return (epochs - mean) / std

    def transform(self, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bandpass → epoch → reject artifacts → normalize. Returns (epochs, mask)."""
        filtered = self.bandpass(signal)
        epochs = self.epoch(filtered)
        clean, mask = self.reject_artifacts(epochs)
        normalized = self.normalize(clean)
        return normalized, mask

    # ── Serialization ──────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Persist fitted normalization statistics to JSON."""
        if self._channel_mean is None:
            raise RuntimeError("Preprocessor has not been fitted.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "channel_mean": self._channel_mean.tolist(),
            "channel_std": self._channel_std.tolist(),
            "config": {
                "sfreq": self.config.sfreq,
                "l_freq": self.config.l_freq,
                "h_freq": self.config.h_freq,
                "filter_order": self.config.filter_order,
                "epoch_len_s": self.config.epoch_len_s,
                "epoch_overlap_s": self.config.epoch_overlap_s,
                "artifact_threshold_uv": self.config.artifact_threshold_uv,
                "reject_flat_epochs": self.config.reject_flat_epochs,
            },
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "EEGPreprocessor":
        """Restore a fitted preprocessor from disk."""
        with open(path) as f:
            payload = json.load(f)
        config = PreprocessConfig(**payload["config"])
        proc = cls(config)
        proc._channel_mean = np.array(payload["channel_mean"])
        proc._channel_std = np.array(payload["channel_std"])
        return proc

    @property
    def is_fitted(self) -> bool:
        return self._channel_mean is not None
