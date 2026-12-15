"""TransformerClassifier for supervised and SSL-pretrained downstream tasks.

Combines PatchEmbedding + EEGTransformerEncoder + ClassificationHead.
Supports three usage modes:
  scratch        — train all layers from random initialization
  linear_probe   — load pretrained encoder, freeze it, train head only
  fine_tune      — load pretrained encoder, train all layers end-to-end
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor

from neurobridge.models.embedding import PatchEmbedding
from neurobridge.models.encoder import EEGTransformerEncoder, TransformerConfig
from neurobridge.models.heads import ClassificationHead


class TransformerClassifier(nn.Module):
    """Patch-based transformer for EEG classification.

    After instantiation:
    - For linear_probe/fine_tune: call load_ssl_encoder(checkpoint_path)
    - For linear_probe: call freeze_encoder() after loading weights
    - For fine_tune: leave encoder unfrozen (default)
    - For scratch: skip both — train everything from random init
    """

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        patch_len: int,
        encoder_cfg: TransformerConfig,
        n_classes: int,
        clf_hidden_dim: int = 0,
        clf_dropout: float = 0.1,
        embed_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self._encoder_frozen: bool = False
        self.embedding = PatchEmbedding(
            n_channels=n_channels,
            patch_len=patch_len,
            d_model=encoder_cfg.d_model,
            n_times=n_times,
            dropout=embed_dropout,
        )
        self.encoder = EEGTransformerEncoder(encoder_cfg)
        self.head = ClassificationHead(
            d_model=encoder_cfg.d_model,
            n_classes=n_classes,
            hidden_dim=clf_hidden_dim,
            dropout=clf_dropout,
        )

    def forward(self, x: Tensor) -> Tensor:
        """(B, C, T) → (B, n_classes) logits."""
        tokens = self.embedding(x)
        pooled = self.encoder(tokens, pool=True)
        return self.head(pooled)

    def train(self, mode: bool = True) -> "TransformerClassifier":
        """Override to keep frozen encoder in eval mode during training.

        When the Trainer calls model.train(), Dropout in nn.Dropout is
        re-activated for all submodules. If the encoder is frozen (linear probe),
        we must immediately re-set those submodules to eval so their Dropout
        remains disabled — otherwise the fixed features are corrupted each step.
        """
        super().train(mode)
        if self._encoder_frozen:
            self.embedding.eval()
            self.encoder.eval()
        return self

    def load_ssl_encoder(self, checkpoint_path: str | Path) -> None:
        """Load PatchEmbedding and EEGTransformerEncoder from an MSM checkpoint.

        The MSM checkpoint stores the full MaskedSignalModel state dict, which
        includes embedding.*, encoder.*, reconstruction_head.*, and mask_token.
        Only embedding and encoder keys are loaded here; the head stays random.
        """
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        msm_state = ckpt["model_state"]

        own_state = self.state_dict()
        to_load = {}
        skipped = []
        for k, v in msm_state.items():
            if k in own_state:
                to_load[k] = v
            else:
                skipped.append(k)

        missing, unexpected = self.load_state_dict(to_load, strict=False)

        # Only head keys should be missing; anything else is unexpected.
        head_keys = {k for k in own_state if k.startswith("head.")}
        non_head_missing = [k for k in missing if k not in head_keys]
        if non_head_missing:
            raise RuntimeError(
                f"load_ssl_encoder: unexpected missing keys (not head): {non_head_missing}"
            )
        if unexpected:
            raise RuntimeError(
                f"load_ssl_encoder: unexpected keys in checkpoint: {unexpected}"
            )
        print(
            f"[TransformerClassifier] Loaded SSL encoder from {checkpoint_path}. "
            f"Skipped MSM-only keys: {skipped}"
        )

    def freeze_encoder(self) -> None:
        """Freeze embedding + encoder parameters (linear probe mode).

        Also sets both submodules to eval mode so Dropout is disabled.
        The train() override keeps them in eval even when model.train() is called.
        """
        for p in self.embedding.parameters():
            p.requires_grad_(False)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self._encoder_frozen = True
        self.embedding.eval()
        self.encoder.eval()

    def unfreeze_encoder(self) -> None:
        """Unfreeze embedding + encoder parameters (fine-tune mode)."""
        for p in self.embedding.parameters():
            p.requires_grad_(True)
        for p in self.encoder.parameters():
            p.requires_grad_(True)
        self._encoder_frozen = False

    def param_count(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
