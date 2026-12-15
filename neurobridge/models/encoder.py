"""Compact transformer encoder for EEG sequences.

Designed to fit comfortably within 10 GB MIG VRAM at realistic EEG batch sizes.
The default "tiny" configuration is:
  d_model=64, n_heads=4, n_layers=4, ffn_ratio=4, dropout=0.1

Memory estimate (batch=64, n_patches=40, d_model=64):
  Attention matrix: 64 * 4 * 40 * 40 * 4 bytes = ~1.6 MB
  Per-layer activations: ~64 * 40 * 64 * 4 bytes * 4 layers ≈ 2.6 MB
  Well within the 8 GB target.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class TransformerConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 4
    ffn_ratio: int = 4       # feed-forward hidden dim = ffn_ratio * d_model
    dropout: float = 0.1
    attn_dropout: float = 0.0
    pre_norm: bool = True    # Pre-LN (more stable than Post-LN for small models)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=cfg.d_model,
            num_heads=cfg.n_heads,
            dropout=cfg.attn_dropout,
            batch_first=True,
        )
        ffn_dim = cfg.d_model * cfg.ffn_ratio
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(ffn_dim, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )
        self.pre_norm = cfg.pre_norm

    def forward(self, x: Tensor, src_key_padding_mask: Tensor | None = None) -> Tensor:
        if self.pre_norm:
            residual = x
            x = self.norm1(x)
            attn_out, _ = self.attn(x, x, x, key_padding_mask=src_key_padding_mask)
            x = residual + attn_out
            residual = x
            x = self.norm2(x)
            x = residual + self.ffn(x)
        else:
            attn_out, _ = self.attn(x, x, x, key_padding_mask=src_key_padding_mask)
            x = self.norm1(x + attn_out)
            x = self.norm2(x + self.ffn(x))
        return x


class EEGTransformerEncoder(nn.Module):
    """Stack of transformer blocks. Returns per-patch embeddings or pooled summary.

    Can be used as:
    - A feature extractor: call encode() to get (B, P, D) patch embeddings
    - A backbone: call forward() with pool=True to get (B, D) epoch embedding
    """

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x: Tensor, pool: bool = True) -> Tensor:
        """x: (B, P, D) patch tokens.

        Returns (B, D) mean-pooled embedding if pool=True, else (B, P, D).
        """
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        if pool:
            return x.mean(dim=1)  # (B, D)
        return x  # (B, P, D)

    def encode(self, x: Tensor) -> Tensor:
        """Return (B, P, D) patch-level embeddings (for reconstruction tasks)."""
        return self.forward(x, pool=False)

    @property
    def d_model(self) -> int:
        return self.cfg.d_model

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
