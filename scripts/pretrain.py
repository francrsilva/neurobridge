#!/usr/bin/env python
"""SSL pretraining via masked signal modelling.

Usage:
    python scripts/pretrain.py         # uses configs/config.yaml defaults
    python scripts/pretrain.py training.batch_size=16 model.n_layers=6

Requires:
    - Preprocessed data (run scripts/preprocess.py first)
    - Subject splits at paths.splits
"""
from __future__ import annotations

import os
import random
import subprocess
from pathlib import Path

import hydra
import mlflow
import torch
from omegaconf import DictConfig, OmegaConf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from neurobridge.data.dataset import EEGDataset, build_dataloader
from neurobridge.data.splits import load_splits, splits_fingerprint
from neurobridge.models.encoder import TransformerConfig
from neurobridge.ssl.masked_modeling import MaskedSignalModel, zero_prediction_mse
from neurobridge.training.trainer import Trainer, TrainerConfig


def _git_hash() -> str:
    # Prefer the hash injected from Windows at sbatch submission time.
    env_hash = os.environ.get("GIT_COMMIT", "").strip()
    if env_hash:
        return env_hash
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    splits = load_splits(cfg.paths.splits)
    splits.validate()
    fingerprint = splits_fingerprint(splits)

    # SSL-internal subject split.
    # ssl_val_n == 0 → use global val subjects (original behaviour; contaminates downstream eval).
    # ssl_val_n > 0  → hold that many subjects from global train for SSL checkpoint selection,
    #                   keeping global val/test subjects strictly unseen during SSL.
    ssl_val_n = int(getattr(cfg.training, "ssl_val_n", 0))
    if ssl_val_n > 0:
        rng_ssl = random.Random(cfg.training.seed + 100)
        ordered = sorted(splits.train)
        rng_ssl.shuffle(ordered)
        ssl_val_subjects   = ordered[:ssl_val_n]
        ssl_train_subjects = ordered[ssl_val_n:]
        print(
            f"[pretrain] SSL-internal split: {len(ssl_train_subjects)} train, "
            f"{len(ssl_val_subjects)} val (from global train pool). "
            "Global val/test subjects are NOT used for SSL checkpoint selection."
        )
    else:
        ssl_train_subjects = splits.train
        ssl_val_subjects   = splits.val
        print(
            "[pretrain] Using global val subjects for SSL checkpoint selection "
            "(ssl_val_n=0). This may bias downstream evaluation. "
            "Use ssl_pretrain_clean.yaml for a strict split."
        )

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

    n_params = model.param_count()
    n_enc_params = model.encoder.param_count()
    print(f"[pretrain] Model parameters: {n_params:,}")
    print(f"[pretrain] Encoder parameters: {n_enc_params:,}")

    num_workers = 4 if torch.cuda.is_available() else 0
    train_ds = EEGDataset(cfg.paths.data_processed, ssl_train_subjects)
    val_ds = EEGDataset(cfg.paths.data_processed, ssl_val_subjects)
    train_loader = build_dataloader(
        train_ds, cfg.training.batch_size,
        shuffle=True, num_workers=num_workers, drop_last=True,
    )
    val_loader = build_dataloader(
        val_ds, cfg.training.batch_size,
        shuffle=False, num_workers=num_workers, drop_last=False,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
        betas=(cfg.training.beta1, cfg.training.beta2),
    )

    warmup = int(cfg.training.warmup_epochs)
    remaining = max(1, int(cfg.training.max_epochs) - warmup)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup),
            CosineAnnealingLR(optimizer, T_max=remaining),
        ],
        milestones=[warmup],
    )

    trainer_cfg = TrainerConfig(
        max_epochs=cfg.training.max_epochs,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        grad_clip_norm=cfg.training.grad_clip_norm,
        use_amp=cfg.training.use_amp,
        amp_dtype=cfg.training.amp_dtype,
        checkpoint_dir=cfg.training.checkpoint_dir,
        save_every_n_epochs=cfg.training.save_every_n_epochs,
        gpu_safety_threshold_mib=cfg.training.gpu_safety_threshold_mib,
        seed=cfg.training.seed,
        patience=cfg.training.patience,
        monitor_metric=cfg.training.monitor_metric,
        monitor_mode=cfg.training.monitor_mode,
        track_bacc=False,  # SSL mode — no labels
    )

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    with mlflow.start_run() as run:
        mlflow.set_tag("git_commit", _git_hash())
        mlflow.set_tag("splits_fingerprint", fingerprint)
        mlflow.log_params({
            "seed":                cfg.training.seed,
            "model":               "masked_signal_model",
            "n_channels":          cfg.model.n_channels,
            "n_times":             cfg.model.n_times,
            "patch_len":           cfg.model.patch_len,
            "mask_ratio":          cfg.model.mask_ratio,
            "d_model":             cfg.model.d_model,
            "n_heads":             cfg.model.n_heads,
            "n_layers":            cfg.model.n_layers,
            "max_epochs":          cfg.training.max_epochs,
            "warmup_epochs":       cfg.training.warmup_epochs,
            "patience":            cfg.training.patience,
            "lr":                  cfg.training.lr,
            "weight_decay":        cfg.training.weight_decay,
            "batch_size":          cfg.training.batch_size,
            "grad_accum":          cfg.training.gradient_accumulation_steps,
            "optimizer":           "adamw",
            "scheduler":           "cosine_warmup",
            "n_params":            n_params,
            "n_enc_params":        n_enc_params,
            "n_train_subj":        len(ssl_train_subjects),
            "n_val_subj":          len(ssl_val_subjects),
            "ssl_val_n":           ssl_val_n,
            "uses_internal_ssl_split": ssl_val_n > 0,
        })
        mlflow.log_dict(OmegaConf.to_container(cfg, resolve=True), "hydra_config.yaml")

        trainer = Trainer(
            model=model,
            config=trainer_cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            mlflow_run=run,
        )

        print(f"[pretrain] Training on {trainer.device}.")
        history = trainer.fit()

        final_epoch = len(history["train_loss"])
        print(
            f"[pretrain] Finished after {final_epoch} epoch(s). "
            f"Best val_loss: {trainer._best_metric:.4f}"
        )

        # Zero-prediction baseline: E[patchify(x)²] on the val set.
        # For z-score normalised EEG this should be ≈ 1.0. A val_loss far below
        # this value is anomalous and may indicate data leakage or a loss bug.
        zero_pred_mse = zero_prediction_mse(model, val_loader, trainer.device)
        mlflow.log_metric("val_zero_pred_mse", zero_pred_mse)
        print(
            f"[pretrain] Zero-prediction baseline MSE: {zero_pred_mse:.4f}"
            f"  (expected ≈ 1.0; best val_loss {trainer._best_metric:.4f})"
        )

        if torch.cuda.is_available():
            peak_alloc = torch.cuda.max_memory_allocated() / 1024**2
            peak_reserved = torch.cuda.max_memory_reserved() / 1024**2
            mlflow.log_metrics({
                "peak_gpu_allocated_mib": peak_alloc,
                "peak_gpu_reserved_mib": peak_reserved,
            })
            print(f"[pretrain] Peak GPU allocated: {peak_alloc:.0f} MiB")
            print(f"[pretrain] Peak GPU reserved:  {peak_reserved:.0f} MiB")

        print(f"[pretrain] Run ID: {run.info.run_id}")


if __name__ == "__main__":
    main()
