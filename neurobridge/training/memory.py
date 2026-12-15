"""GPU memory monitoring utilities.

Records peak allocated and reserved memory at key points during training.
All measurements are reported in MiB for readability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class MemorySnapshot:
    allocated_mib: float
    reserved_mib: float
    peak_allocated_mib: float
    peak_reserved_mib: float
    device: str


@dataclass
class GPUMemoryMonitor:
    """Wraps torch.cuda memory queries and tracks the maximum seen."""

    device: torch.device
    _peak_allocated: float = field(default=0.0, init=False)
    _peak_reserved: float = field(default=0.0, init=False)

    def snapshot(self) -> Optional[MemorySnapshot]:
        """Return current memory state, or None if CUDA is unavailable."""
        if not torch.cuda.is_available():
            return None
        allocated = torch.cuda.memory_allocated(self.device) / 1024**2
        reserved = torch.cuda.memory_reserved(self.device) / 1024**2
        peak_alloc = torch.cuda.max_memory_allocated(self.device) / 1024**2
        peak_res = torch.cuda.max_memory_reserved(self.device) / 1024**2

        self._peak_allocated = max(self._peak_allocated, peak_alloc)
        self._peak_reserved = max(self._peak_reserved, peak_res)

        return MemorySnapshot(
            allocated_mib=allocated,
            reserved_mib=reserved,
            peak_allocated_mib=peak_alloc,
            peak_reserved_mib=peak_res,
            device=str(self.device),
        )

    def reset_peak(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        self._peak_allocated = 0.0
        self._peak_reserved = 0.0

    @property
    def session_peak_allocated_mib(self) -> float:
        return self._peak_allocated

    @property
    def session_peak_reserved_mib(self) -> float:
        return self._peak_reserved

    def check_safety_threshold(
        self, threshold_mib: float = 8192.0
    ) -> None:
        """Raise if peak reserved memory exceeds the safety threshold.

        Reserved memory (torch.cuda.max_memory_reserved) is the pool the CUDA
        allocator holds from the device — it is always >= peak allocated and is
        what determines proximity to an OOM. The threshold is checked after each
        training epoch, so it cannot prevent an OOM that occurs within a single
        batch step.

        The MIG hardware enforces the hard device limit independently.
        """
        snap = self.snapshot()
        if snap is None:
            return
        if snap.peak_reserved_mib > threshold_mib:
            raise RuntimeError(
                f"Peak GPU reserved {snap.peak_reserved_mib:.0f} MiB exceeds "
                f"safety threshold {threshold_mib:.0f} MiB. "
                f"Reduce batch size or use gradient accumulation."
            )


def log_gpu_memory(
    monitor: GPUMemoryMonitor,
    step: int,
    prefix: str = "",
) -> dict[str, float]:
    """Take a snapshot and return a metrics dict suitable for MLflow logging."""
    snap = monitor.snapshot()
    if snap is None:
        return {}
    tag = f"{prefix}/" if prefix else ""
    return {
        f"{tag}gpu_allocated_mib": snap.allocated_mib,
        f"{tag}gpu_reserved_mib": snap.reserved_mib,
        f"{tag}gpu_peak_allocated_mib": snap.peak_allocated_mib,
        f"{tag}gpu_peak_reserved_mib": snap.peak_reserved_mib,
    }
