#!/usr/bin/env python
"""Per-subject evaluation of a trained checkpoint.

Evaluates only the validation subjects (never test or fewshot). Each subject's
trials are run independently to expose subject-level variance hidden by pooled
metrics.

Usage (on Vulpix):
    python scripts/eval_per_subject.py \\
        model=eegnet \\
        training=eegnet_baseline

Output:
    ${training.checkpoint_dir}/per_subject_metrics.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig

from neurobridge.data.dataset import EEGDataset, build_dataloader
from neurobridge.data.splits import load_splits
from neurobridge.evaluation.metrics import (
    balanced_accuracy,
    expected_calibration_error,
    macro_f1,
)


def _build_model(cfg: DictConfig) -> nn.Module:
    name = cfg.model.name
    if name == "eegnet":
        from neurobridge.models.eegnet import EEGNet
        return EEGNet(
            n_channels=int(cfg.dataset.n_channels),
            n_times=int(cfg.dataset.n_times),
            n_classes=int(cfg.dataset.n_classes),
            sfreq=float(cfg.dataset.sfreq),
            F1=int(cfg.model.F1),
            D=int(cfg.model.D),
            F2=int(cfg.model.F2),
            dropout=float(cfg.model.dropout),
        )
    raise ValueError(f"Unknown model '{name}' in eval_per_subject.py.")


def _evaluate_subject(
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

    return {
        "n_trials":          len(labels_arr),
        "balanced_accuracy": float(balanced_accuracy(labels_arr, preds)),
        "accuracy":          float((preds == labels_arr).mean()),
        "macro_f1":          float(macro_f1(labels_arr, preds)),
        "cross_entropy":     ce,
        "ece":               float(expected_calibration_error(labels_arr, probs_arr)),
    }


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    processed_dir = Path(cfg.paths.data_processed)
    splits_path = Path(cfg.paths.splits)
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_path = ckpt_dir / "best.pt"

    if not splits_path.exists():
        print(f"[eval] ERROR: splits not found at {splits_path}.")
        sys.exit(1)

    if not ckpt_path.exists():
        print(f"[eval] ERROR: checkpoint not found at {ckpt_path}.")
        print("  Run training first, then transfer the checkpoint to Vulpix.")
        sys.exit(1)

    splits = load_splits(splits_path)
    splits.validate()

    print(f"[eval] Evaluating {len(splits.val)} validation subjects.")
    print(f"[eval] Test subjects ({len(splits.test)}) and fewshot subjects ({len(splits.fewshot)}) are excluded.")
    print(f"[eval] Checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] Device: {device}")

    model = _build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    num_workers = 4 if torch.cuda.is_available() else 0

    rows: list[dict] = []
    for subject_id in sorted(splits.val):
        try:
            subj_ds = EEGDataset(processed_dir, [subject_id])
        except FileNotFoundError as e:
            print(f"[eval] WARNING: skipping {subject_id}: {e}")
            continue

        loader = build_dataloader(
            subj_ds,
            batch_size=128,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
        )
        metrics = _evaluate_subject(model, loader, device)
        rows.append({"subject_id": subject_id, **metrics})
        print(
            f"  {subject_id}: bacc={metrics['balanced_accuracy']:.4f}  "
            f"f1={metrics['macro_f1']:.4f}  ce={metrics['cross_entropy']:.4f}  "
            f"ece={metrics['ece']:.4f}  n={metrics['n_trials']}"
        )

    if not rows:
        print("[eval] ERROR: no subjects evaluated.")
        sys.exit(1)

    import csv
    metric_keys = ["balanced_accuracy", "accuracy", "macro_f1", "cross_entropy", "ece"]

    out_path = ckpt_dir / "per_subject_metrics.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject_id", "n_trials"] + metric_keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[eval] Saved per-subject metrics to {out_path}")

    # Summary
    vals = {k: np.array([r[k] for r in rows]) for k in metric_keys}
    print("\n[eval] Summary across validation subjects:")
    for k in metric_keys:
        print(f"  {k}: {vals[k].mean():.4f} ± {vals[k].std():.4f}  "
              f"[min={vals[k].min():.4f}, max={vals[k].max():.4f}]")


if __name__ == "__main__":
    main()
