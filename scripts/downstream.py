#!/usr/bin/env python
"""Downstream classification with the transformer encoder.

Supports three modes via training.mode:
  scratch       — supervised from random initialisation
  linear_probe  — SSL encoder frozen, head only
  fine_tune     — SSL encoder unfrozen, end-to-end training

Usage (on Vulpix):
    # From random init
    python scripts/downstream.py \\
        training=downstream_scratch \\
        mlflow.experiment_name=transformer_scratch

    # Linear probe on pretrained encoder
    python scripts/downstream.py \\
        training=downstream_probe \\
        mlflow.experiment_name=transformer_linear_probe

    # Full fine-tuning from pretrained encoder
    python scripts/downstream.py \\
        training=downstream_finetune \\
        mlflow.experiment_name=transformer_finetune

Requires:
    - Preprocessed data: scripts/preprocess.py
    - Subject splits at paths.splits
    - For linear_probe/fine_tune: SSL checkpoint at training.ssl_checkpoint
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from neurobridge.data.dataset import EEGDataset, build_dataloader
from neurobridge.data.splits import load_splits, splits_fingerprint
from neurobridge.evaluation.metrics import (
    balanced_accuracy,
    expected_calibration_error,
    macro_f1,
    risk_coverage_curve,
)
from neurobridge.models.classifier import TransformerClassifier
from neurobridge.models.encoder import TransformerConfig
from neurobridge.training.trainer import Trainer, TrainerConfig


def _git_hash() -> str:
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


def _evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    preds = probs_arr.argmax(axis=1)

    ce = float(-np.log(
        np.clip(probs_arr[np.arange(len(labels_arr)), labels_arr], 1e-9, 1.0)
    ).mean())

    rc = risk_coverage_curve(labels_arr, probs_arr)
    return {
        "balanced_accuracy": float(balanced_accuracy(labels_arr, preds)),
        "macro_f1":          float(macro_f1(labels_arr, preds)),
        "cross_entropy":     ce,
        "ece":               float(expected_calibration_error(labels_arr, probs_arr)),
        "rc_100":            float(rc.get(1.0, float("nan"))),
        "rc_90":             float(rc.get(0.9, float("nan"))),
        "rc_80":             float(rc.get(0.8, float("nan"))),
        "rc_70":             float(rc.get(0.7, float("nan"))),
    }


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    mode = str(cfg.training.mode)
    if mode not in ("scratch", "linear_probe", "fine_tune"):
        print(f"[downstream] ERROR: training.mode must be scratch/linear_probe/fine_tune, got '{mode}'.")
        sys.exit(1)

    processed_dir = Path(cfg.paths.data_processed)
    splits_path = Path(cfg.paths.splits)
    ckpt_dir = Path(cfg.training.checkpoint_dir)

    if not splits_path.exists():
        print(f"[downstream] ERROR: splits not found at {splits_path}.")
        sys.exit(1)

    splits = load_splits(splits_path)
    splits.validate()
    fingerprint = splits_fingerprint(splits)

    ssl_ckpt_path = getattr(cfg.training, "ssl_checkpoint", None)
    if mode in ("linear_probe", "fine_tune") and not ssl_ckpt_path:
        print(f"[downstream] ERROR: training.ssl_checkpoint is required for mode '{mode}'.")
        sys.exit(1)

    print(f"[downstream] Mode: {mode}")
    if ssl_ckpt_path:
        print(f"[downstream] SSL checkpoint: {ssl_ckpt_path}")

    num_workers = 4 if torch.cuda.is_available() else 0

    try:
        train_ds = EEGDataset(processed_dir, splits.train)
        val_ds   = EEGDataset(processed_dir, splits.val)
    except FileNotFoundError as e:
        print(f"[downstream] ERROR: {e}")
        sys.exit(1)

    print(
        f"[downstream] Dataset: {len(train_ds)} train trials, "
        f"{len(val_ds)} val trials, {train_ds.n_classes} classes."
    )

    train_loader = build_dataloader(
        train_ds, int(cfg.training.batch_size),
        shuffle=True, num_workers=num_workers, drop_last=True,
    )
    val_loader = build_dataloader(
        val_ds, int(cfg.training.batch_size),
        shuffle=False, num_workers=num_workers, drop_last=False,
    )

    encoder_cfg = TransformerConfig(
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        ffn_ratio=cfg.model.ffn_ratio,
        dropout=cfg.model.dropout,
        attn_dropout=cfg.model.attn_dropout,
        pre_norm=cfg.model.pre_norm,
    )
    model = TransformerClassifier(
        n_channels=cfg.model.n_channels,
        n_times=cfg.model.n_times,
        patch_len=cfg.model.patch_len,
        encoder_cfg=encoder_cfg,
        n_classes=cfg.model.n_classes,
        embed_dropout=cfg.model.embed_dropout,
    )

    if mode in ("linear_probe", "fine_tune"):
        model.load_ssl_encoder(ssl_ckpt_path)

    if mode == "linear_probe":
        model.freeze_encoder()
        print("[downstream] Encoder frozen (linear probe).")

    n_trainable = model.param_count(trainable_only=True)
    n_total = model.param_count(trainable_only=False)
    print(f"[downstream] Trainable parameters: {n_trainable:,} / {n_total:,} total.")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(cfg.training.lr),
        weight_decay=float(cfg.training.weight_decay),
        betas=(float(cfg.training.beta1), float(cfg.training.beta2)),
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
        max_epochs=int(cfg.training.max_epochs),
        gradient_accumulation_steps=int(cfg.training.gradient_accumulation_steps),
        grad_clip_norm=float(cfg.training.grad_clip_norm),
        use_amp=bool(cfg.training.use_amp),
        amp_dtype=str(cfg.training.amp_dtype),
        checkpoint_dir=str(ckpt_dir),
        save_every_n_epochs=int(cfg.training.save_every_n_epochs),
        gpu_safety_threshold_mib=float(cfg.training.gpu_safety_threshold_mib),
        seed=int(cfg.training.seed),
        patience=int(cfg.training.patience),
        monitor_metric=str(cfg.training.monitor_metric),
        monitor_mode=str(cfg.training.monitor_mode),
        track_bacc=True,
    )

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    with mlflow.start_run() as run:
        mlflow.set_tag("git_commit", _git_hash())
        mlflow.set_tag("splits_fingerprint", fingerprint)
        mlflow.set_tag("downstream_mode", mode)
        mlflow.log_params({
            "seed":                trainer_cfg.seed,
            "model":               "transformer_classifier",
            "downstream_mode":     mode,
            "n_channels":          cfg.model.n_channels,
            "n_times":             cfg.model.n_times,
            "patch_len":           cfg.model.patch_len,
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
            "n_trainable_params":  n_trainable,
            "n_total_params":      n_total,
            "n_train_subj":        len(splits.train),
            "n_val_subj":          len(splits.val),
            "ssl_checkpoint":      str(ssl_ckpt_path) if ssl_ckpt_path else "none",
        })
        mlflow.log_dict(OmegaConf.to_container(cfg, resolve=True), "hydra_config.yaml")

        trainer = Trainer(
            model=model,
            config=trainer_cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=nn.CrossEntropyLoss(),
            mlflow_run=run,
        )

        print(f"[downstream] Training on {trainer.device}.")
        history = trainer.fit()

        final_epoch = len(history["train_loss"])
        print(
            f"[downstream] Finished after {final_epoch} epoch(s). "
            f"Best {trainer_cfg.monitor_metric}: {trainer._best_metric:.4f}"
        )

        if torch.cuda.is_available():
            peak_alloc = torch.cuda.max_memory_allocated() / 1024**2
            peak_reserved = torch.cuda.max_memory_reserved() / 1024**2
            mlflow.log_metrics({
                "peak_gpu_allocated_mib": peak_alloc,
                "peak_gpu_reserved_mib": peak_reserved,
            })
            print(f"[downstream] GPU peak allocated: {peak_alloc:.0f} MiB / reserved: {peak_reserved:.0f} MiB")

        best_ckpt = ckpt_dir / "best.pt"
        if best_ckpt.exists():
            trainer.load_checkpoint(best_ckpt)
        else:
            print("[downstream] WARNING: no best.pt found; using last weights.")

        val_metrics = _evaluate(model, val_loader, trainer.device)
        mlflow.log_metrics({f"final_{k}": v for k, v in val_metrics.items()})

        print(f"\n[downstream] Final val metrics (best checkpoint):")
        for k, v in val_metrics.items():
            print(f"  {k}: {v:.4f}")

        # Per-subject breakdown for val subjects.
        per_subject_rows: list[dict] = []
        for subj in splits.val:
            try:
                subj_ds = EEGDataset(processed_dir, [subj])
            except (FileNotFoundError, RuntimeError):
                continue
            if len(subj_ds) == 0:
                continue
            subj_loader = build_dataloader(
                subj_ds, int(cfg.training.batch_size),
                shuffle=False, num_workers=num_workers, drop_last=False,
            )
            m = _evaluate(model, subj_loader, trainer.device)
            per_subject_rows.append({"subject": subj, **m})

        if per_subject_rows:
            metric_keys = [k for k in per_subject_rows[0] if k != "subject"]
            subj_vals = {k: [r[k] for r in per_subject_rows] for k in metric_keys}
            mlflow.log_metrics({f"subj_mean_{k}": float(np.mean(v)) for k, v in subj_vals.items()})
            mlflow.log_metrics({f"subj_std_{k}":  float(np.std(v))  for k, v in subj_vals.items()})

            ckpt_dir.mkdir(parents=True, exist_ok=True)
            csv_path = ckpt_dir / "per_subject_metrics.csv"
            with open(csv_path, "w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["subject"] + metric_keys)
                writer.writeheader()
                writer.writerows(per_subject_rows)
            mlflow.log_artifact(str(csv_path))

            mean_b = float(np.mean(subj_vals["balanced_accuracy"]))
            std_b  = float(np.std(subj_vals["balanced_accuracy"]))
            print(f"\n[downstream] Per-subject val ({len(per_subject_rows)} subjects):")
            for row in per_subject_rows:
                print(f"  {row['subject']}: bacc={row['balanced_accuracy']:.4f}")
            print(f"  mean±std bacc: {mean_b:.4f} ± {std_b:.4f}")

        print(f"\n[downstream] Run ID: {run.info.run_id}")


if __name__ == "__main__":
    main()
