"""Task heads attached to the transformer encoder.

ClassificationHead: for supervised motor-imagery decoding (linear probe or fine-tune).
ReconstructionHead: for self-supervised masked signal modelling.
"""
from __future__ import annotations

import torch.nn as nn
from torch import Tensor


class ClassificationHead(nn.Module):
    """Linear or MLP head for classification.

    frozen=True → only this head is trained (linear probe).
    frozen=False → encoder + head are trained jointly (fine-tuning).
    """

    def __init__(
        self,
        d_model: int,
        n_classes: int,
        hidden_dim: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim > 0:
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_classes),
            )
        else:
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d_model, n_classes),
            )

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, D) pooled embedding → (B, n_classes) logits."""
        return self.head(x)


class ReconstructionHead(nn.Module):
    """Per-patch reconstruction head for masked signal modelling.

    Projects each patch token back to the original patch space (C * patch_len).
    The output at masked positions is compared against the original signal.
    """

    def __init__(
        self,
        d_model: int,
        n_channels: int,
        patch_len: int,
    ) -> None:
        super().__init__()
        self.target_dim = n_channels * patch_len
        self.proj = nn.Linear(d_model, self.target_dim)

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, P, D) patch embeddings → (B, P, C*patch_len) reconstructed patches."""
        return self.proj(x)
