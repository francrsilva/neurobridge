"""Training and validation loops.

Supports:
- Mixed precision (BF16 preferred; falls back to FP16 or FP32 on CPU)
- Gradient accumulation for larger effective batch sizes
- Checkpoint saving and resumption
- GPU memory monitoring
- MLflow metric logging per epoch
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader


@dataclass
class TrainerConfig:
    # Training loop
    max_epochs: int = 100
    gradient_accumulation_steps: int = 1
    grad_clip_norm: float = 1.0
    # Mixed precision
    use_amp: bool = True
    amp_dtype: str = "bfloat16"   # "bfloat16" | "float16" | "float32"
    # Checkpointing
    checkpoint_dir: str = "experiments/checkpoints"
    save_every_n_epochs: int = 5
    # Memory
    gpu_safety_threshold_mib: float = 8192.0
    # Reproducibility
    seed: int = 42
    # Early stopping
    patience: int = 20
    monitor_metric: str = "val_loss"
    monitor_mode: str = "min"     # "min" | "max"
    # Supervised mode: compute balanced accuracy during validation
    track_bacc: bool = True


class Trainer:
    """Generic training loop. Works for SSL (MSM) and supervised classification.

    The caller provides:
    - model: an nn.Module whose forward() returns (loss, ...) or just a tensor
    - loss_fn: called as loss_fn(model_output, batch) when model doesn't return loss
    - train_loader / val_loader
    - optimizer / scheduler
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainerConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: Optimizer,
        scheduler: Optional[LRScheduler] = None,
        loss_fn: Optional[Callable] = None,
        mlflow_run=None,
    ) -> None:
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.mlflow_run = mlflow_run

        self.device = self._select_device()
        self.model.to(self.device)

        self._scaler = self._build_scaler()
        self._amp_dtype = self._resolve_amp_dtype()

        self._best_metric: float = float("inf") if config.monitor_mode == "min" else float("-inf")
        self._patience_counter: int = 0
        self._global_step: int = 0

        from neurobridge.training.memory import GPUMemoryMonitor
        self._memory = GPUMemoryMonitor(device=self.device)

        self._set_seed(config.seed)

    # ── Setup ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _select_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _build_scaler(self):
        if self.device.type == "cuda" and self.config.use_amp:
            return torch.cuda.amp.GradScaler()
        return None

    def _resolve_amp_dtype(self) -> torch.dtype:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return dtype_map.get(self.config.amp_dtype, torch.bfloat16)

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # ── Training ───────────────────────────────────────────────────────────────

    def fit(self) -> dict[str, list[float]]:
        """Run the full training loop. Returns history dict."""
        history: dict[str, list[float]] = {
            "train_loss": [], "val_loss": [], "val_bacc": []
        }
        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.config.max_epochs + 1):
            train_loss = self._train_epoch(epoch)
            val_loss, val_metrics = self._val_epoch(epoch)
            val_bacc = val_metrics.get("val_bacc")

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            if val_bacc is not None:
                history["val_bacc"].append(val_bacc)

            if self.mlflow_run is not None:
                import mlflow
                log_dict: dict[str, float] = {
                    "train_loss": train_loss, "val_loss": val_loss,
                }
                if val_bacc is not None:
                    log_dict["val_bacc"] = val_bacc
                mlflow.log_metrics(log_dict, step=epoch)

            # Select the value to monitor for early stopping and best-model saving.
            if self.config.monitor_metric == "val_bacc" and val_bacc is not None:
                monitor_value = val_bacc
            else:
                monitor_value = val_loss

            improved = self._check_improvement(monitor_value)
            if improved:
                self.save_checkpoint(ckpt_dir / "best.pt")
                self._patience_counter = 0
            else:
                self._patience_counter += 1

            if self._patience_counter >= self.config.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

            if epoch % self.config.save_every_n_epochs == 0:
                self.save_checkpoint(ckpt_dir / f"epoch_{epoch:04d}.pt")

            if self.scheduler is not None:
                self.scheduler.step()

        return history

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_steps = 0

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(self.train_loader):
            loss = self._compute_loss(batch)
            loss = loss / self.config.gradient_accumulation_steps

            if self._scaler is not None:
                self._scaler.scale(loss).backward()
            else:
                loss.backward()

            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                if self._scaler is not None:
                    self._scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip_norm
                )
                if self._scaler is not None:
                    self._scaler.step(self.optimizer)
                    self._scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad()
                self._global_step += 1

            total_loss += loss.item() * self.config.gradient_accumulation_steps
            n_steps += 1

        self._memory.check_safety_threshold(self.config.gpu_safety_threshold_mib)
        return total_loss / max(n_steps, 1)

    def _val_epoch(self, epoch: int) -> tuple[float, dict[str, float]]:
        self.model.eval()
        total_loss = 0.0
        n_steps = 0
        collect = self.config.track_bacc and self.loss_fn is not None
        all_logits: list[Tensor] = []
        all_labels: list[Tensor] = []

        with torch.no_grad():
            for batch in self.val_loader:
                if isinstance(batch, (list, tuple)):
                    batch = [b.to(self.device) if isinstance(b, Tensor) else b for b in batch]
                    x = batch[0]
                    y = batch[1] if len(batch) > 1 else None
                else:
                    x = batch.to(self.device)
                    y = None

                use_amp = self.device.type == "cuda" and self.config.use_amp
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self._amp_dtype,
                    enabled=use_amp,
                ):
                    output = self.model(x)

                    if isinstance(output, (list, tuple)):
                        loss = output[0]
                    elif self.loss_fn is not None:
                        loss = self.loss_fn(output, y)
                        if collect and y is not None:
                            all_logits.append(output.detach().float().cpu())
                            all_labels.append(y.detach().cpu())
                    else:
                        loss = output

                total_loss += loss.item()
                n_steps += 1

        val_loss = total_loss / max(n_steps, 1)
        extra: dict[str, float] = {}

        if collect and all_logits:
            from neurobridge.evaluation.metrics import balanced_accuracy as _bacc
            import numpy as _np
            logits_np = torch.cat(all_logits).numpy()
            labels_np = torch.cat(all_labels).numpy()
            extra["val_bacc"] = float(_bacc(labels_np, logits_np.argmax(axis=1)))

        return val_loss, extra

    def _compute_loss(self, batch) -> Tensor:
        """Move batch to device and compute loss.

        Batches from EEGDataset are always (x, y) tuples.
        - SSL mode (loss_fn is None): model(x) returns (loss, ...) and y is ignored.
        - Supervised mode (loss_fn provided): model(x) returns logits, loss_fn(logits, y).
        """
        if isinstance(batch, (list, tuple)):
            batch = [b.to(self.device) if isinstance(b, Tensor) else b for b in batch]
            x = batch[0]
            y = batch[1] if len(batch) > 1 else None
        else:
            x = batch.to(self.device)
            y = None

        use_amp = self.device.type == "cuda" and self.config.use_amp
        with torch.autocast(
            device_type=self.device.type,
            dtype=self._amp_dtype,
            enabled=use_amp,
        ):
            output = self.model(x)

            if isinstance(output, (list, tuple)):
                # SSL model returns (loss, pred, mask, ...)
                loss = output[0]
            elif self.loss_fn is not None:
                # Supervised: output is logits, loss_fn computes cross-entropy with y
                loss = self.loss_fn(output, y)
            else:
                loss = output

        return loss

    # ── Checkpointing ──────────────────────────────────────────────────────────

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": (
                    self.scheduler.state_dict() if self.scheduler else None
                ),
                "global_step": self._global_step,
                "best_metric": self._best_metric,
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if ckpt["scheduler_state"] and self.scheduler:
            self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self._global_step = ckpt.get("global_step", 0)
        self._best_metric = ckpt.get("best_metric", self._best_metric)

    def _check_improvement(self, metric: float) -> bool:
        if self.config.monitor_mode == "min":
            improved = metric < self._best_metric
        else:
            improved = metric > self._best_metric
        if improved:
            self._best_metric = metric
        return improved

    @property
    def memory_monitor(self):
        return self._memory
