"""EEG patch/token embedding.

Splits a multichannel EEG epoch into fixed-length time patches and linearly
projects each patch to a d_model-dimensional token. This is the equivalent
of "words" for the transformer.

Shape convention throughout the package:
  B = batch size
  C = EEG channels
  T = time samples
  P = number of patches = T // patch_len
  D = embedding dimension (d_model)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


class PatchEmbedding(nn.Module):
    """Linear projection of flattened time patches into D-dimensional tokens.

    Input : (B, C, T)
    Output: (B, P, D)  where P = T // patch_len

    The entire (C, patch_len) slice is flattened into a vector of length
    C * patch_len and projected by a single linear layer. This preserves
    cross-channel relationships within each patch.
    """

    def __init__(
        self,
        n_channels: int,
        patch_len: int,
        d_model: int,
        n_times: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if n_times % patch_len != 0:
            raise ValueError(
                f"n_times ({n_times}) must be divisible by patch_len ({patch_len})."
            )
        self.n_channels = n_channels
        self.patch_len = patch_len
        self.d_model = d_model
        self.n_patches = n_times // patch_len

        self.proj = nn.Linear(n_channels * patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

        # Learnable positional embeddings — one per patch position.
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.n_patches, d_model)
        )
        self._init_pos_embed()

    def _init_pos_embed(self) -> None:
        # Sinusoidal initialization; the model can override these during training.
        positions = torch.arange(self.n_patches).unsqueeze(1).float()
        dims = torch.arange(self.d_model).unsqueeze(0).float()
        angles = positions / (10000 ** (2 * (dims // 2) / self.d_model))
        angles[:, 0::2] = torch.sin(angles[:, 0::2])
        angles[:, 1::2] = torch.cos(angles[:, 1::2])
        self.pos_embed.data.copy_(angles.unsqueeze(0))

    def patchify(self, x: Tensor) -> Tensor:
        """(B, C, T) → (B, P, C*patch_len)."""
        B, C, T = x.shape
        x = x.reshape(B, C, self.n_patches, self.patch_len)
        x = x.permute(0, 2, 1, 3)           # (B, P, C, patch_len)
        x = x.reshape(B, self.n_patches, -1)  # (B, P, C*patch_len)
        return x

    def forward(self, x: Tensor) -> Tensor:
        """(B, C, T) → (B, P, D)."""
        x = self.patchify(x)       # (B, P, C*patch_len)
        x = self.proj(x)           # (B, P, D)
        x = x + self.pos_embed     # positional information
        return self.dropout(x)

    def extra_repr(self) -> str:
        return (
            f"n_channels={self.n_channels}, patch_len={self.patch_len}, "
            f"d_model={self.d_model}, n_patches={self.n_patches}"
        )
