"""Deterministic subject-level train/val/test/fewshot splits.

A subject appears in exactly one partition. Split manifests are JSON files
committed to the repository; every run uses the same manifest file so
results are reproducible across machines.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass
class SubjectSplits:
    train: list[str]
    val: list[str]
    test: list[str]
    fewshot: list[str]
    seed: int
    dataset_version: str = ""

    def all_subjects(self) -> set[str]:
        return set(self.train) | set(self.val) | set(self.test) | set(self.fewshot)

    def validate(self) -> None:
        """Raise if any subject appears in more than one partition."""
        partitions = {
            "train": self.train,
            "val": self.val,
            "test": self.test,
            "fewshot": self.fewshot,
        }
        seen: dict[str, str] = {}
        for name, subjects in partitions.items():
            for s in subjects:
                if s in seen:
                    raise ValueError(
                        f"Subject '{s}' appears in both '{seen[s]}' and '{name}'."
                        " Splits are invalid — do not proceed with training."
                    )
                seen[s] = name

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SubjectSplits":
        return cls(**d)


def create_splits(
    subject_ids: Sequence[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    fewshot_ratio: float = 0.10,
    seed: int = 42,
    dataset_version: str = "",
) -> SubjectSplits:
    """Partition subjects into train/val/test/fewshot using a fixed seed.

    Ratios are approximate; the algorithm rounds to whole subjects.
    The split is deterministic for a given (subject_ids, seed) pair.
    Shuffling uses a seeded RNG; the order of *subject_ids* does not affect
    the result because the list is sorted before shuffling.
    """
    if val_ratio + test_ratio + fewshot_ratio >= 1.0:
        raise ValueError("val + test + fewshot ratios must be < 1.0")

    ids = sorted(set(subject_ids))
    rng = random.Random(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_test = max(1, round(n * test_ratio))
    n_val = max(1, round(n * val_ratio))
    n_fewshot = max(1, round(n * fewshot_ratio))

    if n_test + n_val + n_fewshot >= n:
        raise ValueError(
            f"Too few subjects ({n}) for the requested split ratios. "
            f"Need at least {n_test + n_val + n_fewshot + 1}."
        )

    test = ids[:n_test]
    val = ids[n_test : n_test + n_val]
    fewshot = ids[n_test + n_val : n_test + n_val + n_fewshot]
    train = ids[n_test + n_val + n_fewshot :]

    splits = SubjectSplits(
        train=train,
        val=val,
        test=test,
        fewshot=fewshot,
        seed=seed,
        dataset_version=dataset_version,
    )
    splits.validate()
    return splits


def save_splits(splits: SubjectSplits, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(splits.to_dict(), f, indent=2)


def load_splits(path: str | Path) -> SubjectSplits:
    with open(path) as f:
        d = json.load(f)
    splits = SubjectSplits.from_dict(d)
    splits.validate()
    return splits


def splits_fingerprint(splits: SubjectSplits) -> str:
    """SHA256 of the canonical JSON representation. Detects accidental edits."""
    canonical = json.dumps(splits.to_dict(), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]
