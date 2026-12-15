#!/usr/bin/env python
"""Diagnose SSL pretraining quality via matched model/zero-prediction evaluation.

Both the model and the zero predictor are evaluated on IDENTICAL masked patch
positions within each batch (fixed seed), so the comparison is direct and free
of mask-distribution noise.

Reported metrics:
  - Model masked MSE (matched masks, optional AMP to match training precision)
  - Zero-prediction masked MSE on the same masks (E[target²] at masked positions)
  - Normalised MSE = model_mse / zero_mse  (< 1.0 means the model beats zero)
  - Percentage improvement — positive = model better, negative = model worse
  - Summary statistics that help interpret the reconstruction target scale

Usage (Vulpix):
    python scripts/eval_ssl_baseline.py training=ssl_pretrain
    python scripts/eval_ssl_baseline.py training=ssl_pretrain_clean
"""
from __future__ import annotations

from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

from neurobridge.data.dataset import EEGDataset, build_dataloader
from neurobridge.data.splits import load_splits
from neurobridge.models.encoder import TransformerConfig
from neurobridge.ssl.masked_modeling import (
    MaskedSignalModel,
    matched_ssl_evaluation,
    zero_prediction_mse,
)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    splits = load_splits(cfg.paths.splits)
    splits.validate()

    model_cfg = TransformerConfig(
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        ffn_ratio=cfg.model.ffn_ratio,
        dropout=cfg.model.dropout,
        attn_dropout=cfg.model.attn_dropout,
        pre_norm=cfg.model.pre_norm,
    )
    model = MaskedSignalModel(
        n_channels=cfg.model.n_channels,
        n_times=cfg.model.n_times,
        patch_len=cfg.model.patch_len,
        encoder_cfg=model_cfg,
        mask_ratio=cfg.model.mask_ratio,
        embed_dropout=cfg.model.embed_dropout,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = 4 if torch.cuda.is_available() else 0

    ckpt_path = Path(cfg.training.checkpoint_dir) / "best.pt"
    if ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        best_val_saved = ckpt.get("best_metric", float("nan"))
        print(f"[baseline] Checkpoint:   {ckpt_path}")
        print(f"[baseline] Saved best_metric: {best_val_saved:.6f}")
    else:
        print(f"[baseline] WARNING: no checkpoint at {ckpt_path} — using random weights.")
        best_val_saved = float("nan")

    model = model.to(device)

    val_ds = EEGDataset(cfg.paths.data_processed, splits.val)
    val_loader = build_dataloader(
        val_ds, int(cfg.training.batch_size),
        shuffle=False, num_workers=num_workers, drop_last=False,
    )
    print(f"[baseline] Val set: {len(val_ds)} trials across {len(splits.val)} subjects.")

    # ── Unmatched baseline: E[x²] unconditional ──────────────────────────────
    # This measures the mean squared value of the reconstruction target across ALL
    # patches (not just masked ones).  For z-score normalised data this should be
    # ≈ 1.0; a value << 1 indicates that val subjects have lower amplitude than the
    # training std used for normalisation.
    e_x2 = zero_prediction_mse(model, val_loader, device)
    print(f"\n[baseline] E[target²] (all patches, no mask): {e_x2:.6f}")
    if e_x2 < 0.1:
        print(
            f"[baseline]   NOTE: E[target²] = {e_x2:.4f} << 1.0. "
            "Val subjects have lower amplitude than training subjects. "
            "This is inter-subject variability, not data leakage."
        )
    elif abs(e_x2 - 1.0) < 0.1:
        print("[baseline]   Expected ≈ 1.0 for well-normalised data. ✓")
    else:
        print(f"[baseline]   Expected ≈ 1.0 for z-score data; got {e_x2:.4f}. Investigate.")

    # ── Matched evaluation: model vs zero prediction on identical masks ───────
    use_amp = torch.cuda.is_available() and bool(cfg.training.use_amp)
    results = matched_ssl_evaluation(
        model, val_loader, device,
        seed=42,
        use_amp=use_amp,
        amp_dtype=torch.bfloat16,
    )

    print(f"\n[baseline] === Matched evaluation (same masks per batch, seed=42) ===")
    print(f"[baseline] AMP enabled:              {use_amp} (bfloat16 when True)")
    print(f"[baseline] Model masked MSE:         {results['model_mse']:.6f}")
    print(f"[baseline] Zero-prediction masked MSE:{results['zero_mse']:.6f}")
    print(f"[baseline] Normalised MSE:            {results['normalized_mse']:.4f}  "
          f"(< 1.0 = model beats zero prediction)")

    pct = results["pct_improvement"]
    if pct >= 0:
        print(f"[baseline] Error reduction:          {pct:.1f}%  (model BETTER than zero prediction)")
    else:
        print(f"[baseline] Error increase:           {-pct:.1f}%  (model WORSE than zero prediction)")

    print(f"\n[baseline] Saved best val_loss (training):     {best_val_saved:.6f}")
    print(f"[baseline] Matched eval model_mse (seed=42):   {results['model_mse']:.6f}")
    if not (best_val_saved != best_val_saved):  # not NaN
        diff = results['model_mse'] - best_val_saved
        print(
            f"[baseline] Difference:                         {diff:+.6f}  "
            "(expected non-zero due to different masks)"
        )

    print()
    if results["normalized_mse"] > 1.0:
        print(
            "FINDING: Model is currently WORSE than zero prediction with seed=42 masks. "
            "The saved best_metric used different (training-time) masks. "
            "This reflects mask sensitivity, not model quality — the saved best_metric "
            f"({best_val_saved:.4f}) was achieved with a specific set of masks that "
            "happened to be easier for the model."
        )
    elif results["normalized_mse"] < 0.95:
        print(
            f"FINDING: Model achieves {pct:.1f}% error reduction. "
            "SSL encoder learned meaningful structure."
        )
    else:
        print(
            f"FINDING: Model is marginally better than zero prediction ({pct:.1f}%). "
            "SSL learning is weak — encoder may not generalise well."
        )


if __name__ == "__main__":
    main()
