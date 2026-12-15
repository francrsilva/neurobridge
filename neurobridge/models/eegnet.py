"""EEGNet: compact depthwise-separable CNN baseline for motor imagery EEG.

Lawhern et al., "EEGNet: A Compact Convolutional Neural Network for EEG-based
Brain-Computer Interfaces", J. Neural Eng. 2018.

Input shape: (B, C, T) — same convention as the transformer, no channel dim squeeze.
Output: (B, n_classes) logits.

This implementation deliberately uses the same input format as the transformer
so that evaluation code and data loaders are shared.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class EEGNet(nn.Module):
    """EEGNet for multichannel motor imagery classification.

    Hyperparameters match the published paper defaults; adjust F1, D, F2
    and kernel sizes for your sampling rate and epoch length via Hydra config.
    """

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        sfreq: float = 250.0,
        F1: int = 8,          # temporal filter bank size
        D: int = 2,           # depth multiplier (depthwise)
        F2: int = 16,         # separable filter bank size (= F1 * D)
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times

        # Temporal kernel ≈ 0.5 s at sfreq.
        kernel_length = int(sfreq * 0.5) | 1  # ensure odd

        # Block 1: temporal conv + depthwise spatial conv
        self.block1 = nn.Sequential(
            # (B, 1, C, T)
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
            # Depthwise: one filter per channel per temporal filter
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )

        # Block 2: separable conv
        sep_kernel = int(sfreq * 0.25) | 1  # ≈ 0.25 s
        self.block2 = nn.Sequential(
            # Depthwise across temporal
            nn.Conv2d(F1 * D, F1 * D, (1, sep_kernel), padding=(0, sep_kernel // 2), groups=F1 * D, bias=False),
            # Pointwise
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )

        # Compute flattened feature size via a dummy forward pass.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            out = self.block2(self.block1(dummy))
            flat_size = out.numel()

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, n_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, C, T) → (B, n_classes) logits."""
        x = x.unsqueeze(1)     # (B, 1, C, T) — Conv2d expects (B, in_channels, H, W)
        x = self.block1(x)
        x = self.block2(x)
        return self.classifier(x)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
