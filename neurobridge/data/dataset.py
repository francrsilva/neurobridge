"""PyTorch datasets and dataloaders for preprocessed EEG epochs.

Epochs are stored as (n_epochs, n_channels, n_times) float32 arrays in
numpy .npy format, one file per subject. Labels are stored in a companion
.npy file. This avoids loading all subjects into RAM.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


class EEGDataset(Dataset):
    """Memory-mapped dataset over preprocessed epoch files.

    Each subject's data is a separate file. Epochs are loaded on-demand from
    numpy arrays — no full-dataset RAM load.

    Expected directory layout::

        processed/
            sub-01_epochs.npy     # (N, C, T) float32
            sub-01_labels.npy     # (N,) int64
            sub-02_epochs.npy
            sub-02_labels.npy
            ...
    """

    def __init__(
        self,
        processed_dir: str | Path,
        subject_ids: list[str],
        label_transform: Optional[dict[int, int]] = None,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.subject_ids = subject_ids
        self.label_transform = label_transform

        self._epochs: list[np.ndarray] = []
        self._labels: list[np.ndarray] = []
        self._index: list[tuple[int, int]] = []  # (subject_idx, epoch_idx)

        for subj_idx, sid in enumerate(subject_ids):
            epochs_path = self.processed_dir / f"{sid}_epochs.npy"
            labels_path = self.processed_dir / f"{sid}_labels.npy"

            if not epochs_path.exists():
                raise FileNotFoundError(f"Missing epochs file: {epochs_path}")
            if not labels_path.exists():
                raise FileNotFoundError(f"Missing labels file: {labels_path}")

            # mmap_mode="r" avoids loading into RAM.
            epochs = np.load(str(epochs_path), mmap_mode="r")
            labels = np.load(str(labels_path), mmap_mode="r")

            if epochs.shape[0] != labels.shape[0]:
                raise ValueError(
                    f"{sid}: epochs ({epochs.shape[0]}) and labels "
                    f"({labels.shape[0]}) have different lengths."
                )

            self._epochs.append(epochs)
            self._labels.append(labels)
            for epoch_idx in range(len(epochs)):
                self._index.append((subj_idx, epoch_idx))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        subj_idx, epoch_idx = self._index[idx]
        epoch = self._epochs[subj_idx][epoch_idx].astype(np.float32)
        label = int(self._labels[subj_idx][epoch_idx])

        if self.label_transform is not None:
            label = self.label_transform.get(label, label)

        return torch.from_numpy(epoch), torch.tensor(label, dtype=torch.long)

    @property
    def n_channels(self) -> int:
        return self._epochs[0].shape[1] if self._epochs else 0

    @property
    def n_times(self) -> int:
        return self._epochs[0].shape[2] if self._epochs else 0

    @property
    def n_classes(self) -> int:
        all_labels = np.concatenate(self._labels)
        return int(np.unique(all_labels).size)

    def class_distribution(self) -> dict[int, int]:
        all_labels = np.concatenate(self._labels)
        unique, counts = np.unique(all_labels, return_counts=True)
        return dict(zip(unique.tolist(), counts.tolist()))


def build_dataloader(
    dataset: EEGDataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
    )
