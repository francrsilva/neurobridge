"""Masked Signal Modelling (MSM) for self-supervised EEG pretraining.

Design choices:
- Mask contiguous time segments, not random patches. EEG signals have local
  temporal structure (oscillatory bursts, event-related potentials); masking
  random isolated patches leaks context through adjacent unmasked tokens.
- Reconstruction target: normalized raw signal in patch space, not a spectrogram.
  Keeps the pipeline simple and avoids an additional feature-extraction stage.
- Mask ratio ≈ 0.50–0.75 is common for time-series MSM; start at 0.65.
- Masked positions receive a learned [MASK] token so the encoder can
  distinguish masked from unmasked without leaking positional statistics.

Architecture:
  PatchEmbedding → EEGTransformerEncoder → ReconstructionHead
  Loss: mean squared error only at masked patch positions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from neurobridge.models.embedding import PatchEmbedding
from neurobridge.models.encoder import EEGTransformerEncoder, TransformerConfig
from neurobridge.models.heads import ReconstructionHead


def mask_eeg_patches(
    n_patches: int,
    mask_ratio: float,
    batch_size: int,
    device: torch.device,
    rng: torch.Generator | None = None,
) -> Tensor:
    """Generate a boolean mask of shape (B, P).

    True = patch is masked (to be predicted). Masking is applied as contiguous
    blocks of ⌈mask_ratio * n_patches⌉ consecutive patches, starting from a
    randomly chosen position within each sample independently.

    Using contiguous masking (not i.i.d. per-patch) because EEG temporal
    structure means adjacent unmasked patches would trivially predict a
    masked patch in the middle.
    """
    n_masked = max(1, round(mask_ratio * n_patches))
    mask = torch.zeros(batch_size, n_patches, dtype=torch.bool, device=device)

    # Random start position for each sample.
    max_start = n_patches - n_masked
    if max_start <= 0:
        mask[:] = True
        return mask

    starts = torch.randint(0, max_start + 1, (batch_size,), device=device, generator=rng)
    for b in range(batch_size):
        s = starts[b].item()
        mask[b, s : s + n_masked] = True

    return mask


class MaskedSignalModel(nn.Module):
    """Full MSM model: embedding + encoder + reconstruction head.

    This is the pretraining model. The encoder component is later reused
    (with a classification head) for downstream motor-imagery decoding.
    """

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        patch_len: int,
        encoder_cfg: TransformerConfig,
        mask_ratio: float = 0.65,
        embed_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.mask_ratio = mask_ratio
        self.patch_len = patch_len
        self.n_channels = n_channels

        self.embedding = PatchEmbedding(
            n_channels=n_channels,
            patch_len=patch_len,
            d_model=encoder_cfg.d_model,
            n_times=n_times,
            dropout=embed_dropout,
        )
        self.encoder = EEGTransformerEncoder(encoder_cfg)
        self.reconstruction_head = ReconstructionHead(
            d_model=encoder_cfg.d_model,
            n_channels=n_channels,
            patch_len=patch_len,
        )

        # Learned [MASK] token replaces masked patch embeddings.
        self.mask_token = nn.Parameter(
            torch.zeros(1, 1, encoder_cfg.d_model)
        )
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode a batch, optionally masking.

        Args:
            x: (B, C, T) input epochs.
            mask: (B, P) boolean mask. True = masked. Generated if None.

        Returns:
            loss: scalar MSM reconstruction loss.
            pred: (B, P, C*patch_len) reconstructed patches.
            mask: (B, P) the mask used (useful for logging).
        """
        B = x.shape[0]
        device = x.device

        if mask is None:
            mask = mask_eeg_patches(
                n_patches=self.embedding.n_patches,
                mask_ratio=self.mask_ratio,
                batch_size=B,
                device=device,
            )

        # Target: patchified original signal (before embedding projection).
        target = self.embedding.patchify(x)  # (B, P, C*patch_len)

        # Embed, then replace masked positions with the mask token.
        tokens = self.embedding(x)           # (B, P, D)
        mask_expanded = mask.unsqueeze(-1)   # (B, P, 1)
        tokens = torch.where(mask_expanded, self.mask_token.expand_as(tokens), tokens)

        # Encode.
        encoded = self.encoder.encode(tokens)  # (B, P, D)

        # Reconstruct.
        pred = self.reconstruction_head(encoded)  # (B, P, C*patch_len)

        # Loss: MSE only at masked positions.
        loss = self._masked_mse(pred, target, mask)
        return loss, pred, mask

    @staticmethod
    def _masked_mse(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
        """MSE averaged over masked patches only."""
        mask_f = mask.unsqueeze(-1).float()          # (B, P, 1)
        diff = (pred - target) ** 2                  # (B, P, C*patch_len)
        masked_loss = (diff * mask_f).sum()
        n_masked = mask_f.sum() * pred.shape[-1]     # total masked elements
        return masked_loss / n_masked.clamp(min=1.0)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def matched_ssl_evaluation(
    model: MaskedSignalModel,
    loader,
    device: torch.device,
    seed: int = 0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Evaluate model and zero-prediction on IDENTICAL masks per batch.

    Both predictors see the same masked positions in each batch, making the
    comparison direct and free of mask-distribution variance.

    Args:
        model: Trained MaskedSignalModel.
        loader: DataLoader returning (x, ...) or just x.
        device: Evaluation device.
        seed: Fixed seed for the mask generator — ensures determinism.
        use_amp: Enable autocast (GPU only) to match training precision.
        amp_dtype: AMP dtype (default bfloat16).

    Returns:
        {
          "model_mse":       mean MSE over masked patches,
          "zero_mse":        E[target²] over masked patches (zero predictor),
          "normalized_mse":  model_mse / zero_mse  (< 1.0 means model beats zero),
          "pct_improvement": (1 - normalized_mse)*100  (positive = improvement),
          "n_batches":       number of batches processed,
        }
    """
    model.eval()
    model_total = 0.0
    zero_total = 0.0
    n = 0

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    use_autocast = use_amp and device.type == "cuda"

    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device) if isinstance(batch, (list, tuple)) else batch.to(device)
            B = x.shape[0]

            # Shared deterministic mask for this batch.
            mask = mask_eeg_patches(
                n_patches=model.embedding.n_patches,
                mask_ratio=model.mask_ratio,
                batch_size=B,
                device=device,
                rng=rng,
            )
            target = model.embedding.patchify(x)  # (B, P, C*patch_len)

            # Zero-prediction MSE on masked positions only.
            zero_loss = MaskedSignalModel._masked_mse(
                torch.zeros_like(target), target, mask
            )
            zero_total += zero_loss.item()

            # Model MSE on the same masked positions.
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
                model_loss, _, _ = model(x, mask=mask)
            model_total += model_loss.item()
            n += 1

    model_mse = model_total / max(n, 1)
    zero_mse  = zero_total  / max(n, 1)

    if zero_mse > 0.0:
        normalized_mse  = model_mse / zero_mse
        pct_improvement = (1.0 - normalized_mse) * 100.0
    else:
        normalized_mse  = float("nan")
        pct_improvement = float("nan")

    return {
        "model_mse":       model_mse,
        "zero_mse":        zero_mse,
        "normalized_mse":  normalized_mse,
        "pct_improvement": pct_improvement,
        "n_batches":       n,
    }


def zero_prediction_mse(
    model: MaskedSignalModel,
    loader,
    device: torch.device,
) -> float:
    """Expected MSE when always predicting zero (null baseline).

    Computes E[patchify(x)²] over the provided loader — the reconstruction
    error a zero predictor would achieve. For z-score normalised EEG this
    should return ≈ 1.0; a large deviation warrants investigation.

    Args:
        model: MaskedSignalModel (only embedding.patchify is used — weights irrelevant).
        loader: DataLoader returning (x, ...) or just x tensors.
        device: target device.

    Returns:
        Mean E[patchify(x)²] averaged over all batches; 0.0 if loader is empty.
    """
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device) if isinstance(batch, (list, tuple)) else batch.to(device)
            target = model.embedding.patchify(x)  # (B, P, C*patch_len)
            total += (target ** 2).mean().item()
            n += 1
    return total / max(n, 1)
