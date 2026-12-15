"""Tests for subject-level splits.

Verifies: no overlap, correct sizes, determinism, validation, serialization.
These tests use only stdlib + numpy and run without PyTorch.
"""
import json
import tempfile
from pathlib import Path

import pytest

from neurobridge.data.splits import (
    SubjectSplits,
    create_splits,
    load_splits,
    save_splits,
    splits_fingerprint,
)

SUBJECTS_20 = [f"sub-{i:02d}" for i in range(1, 21)]
SUBJECTS_9 = [f"sub-{i:02d}" for i in range(1, 10)]


class TestCreateSplits:
    def test_no_overlap(self):
        splits = create_splits(SUBJECTS_20)
        all_ids = splits.all_subjects()
        assert len(all_ids) == len(splits.train) + len(splits.val) + len(splits.test) + len(splits.fewshot)

    def test_all_subjects_assigned(self):
        splits = create_splits(SUBJECTS_20)
        assert splits.all_subjects() == set(SUBJECTS_20)

    def test_deterministic(self):
        a = create_splits(SUBJECTS_20, seed=42)
        b = create_splits(SUBJECTS_20, seed=42)
        assert a.train == b.train
        assert a.val == b.val
        assert a.test == b.test
        assert a.fewshot == b.fewshot

    def test_different_seeds_differ(self):
        a = create_splits(SUBJECTS_20, seed=42)
        b = create_splits(SUBJECTS_20, seed=99)
        assert a.train != b.train

    def test_input_order_does_not_matter(self):
        import random
        rng = random.Random(0)
        shuffled = SUBJECTS_20[:]
        rng.shuffle(shuffled)
        a = create_splits(SUBJECTS_20, seed=42)
        b = create_splits(shuffled, seed=42)
        assert a.train == b.train

    def test_minimum_subjects(self):
        """9 subjects is enough for default ratios."""
        splits = create_splits(SUBJECTS_9)
        assert len(splits.train) >= 1
        splits.validate()

    def test_too_few_subjects_raises(self):
        with pytest.raises(ValueError):
            create_splits(["sub-01", "sub-02", "sub-03"], val_ratio=0.4, test_ratio=0.4, fewshot_ratio=0.4)


class TestValidation:
    def test_duplicate_raises(self):
        bad = SubjectSplits(
            train=["sub-01", "sub-02"],
            val=["sub-02"],  # overlap
            test=["sub-03"],
            fewshot=["sub-04"],
            seed=0,
        )
        with pytest.raises(ValueError, match="sub-02"):
            bad.validate()


class TestSerialization:
    def test_save_load_roundtrip(self):
        splits = create_splits(SUBJECTS_20, seed=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "splits.json"
            save_splits(splits, path)
            loaded = load_splits(path)
        assert loaded.train == splits.train
        assert loaded.val == splits.val
        assert loaded.test == splits.test
        assert loaded.fewshot == splits.fewshot
        assert loaded.seed == splits.seed

    def test_fingerprint_stable(self):
        splits = create_splits(SUBJECTS_20, seed=42)
        fp1 = splits_fingerprint(splits)
        fp2 = splits_fingerprint(splits)
        assert fp1 == fp2

    def test_fingerprint_changes_on_edit(self):
        splits = create_splits(SUBJECTS_20, seed=42)
        fp_before = splits_fingerprint(splits)
        splits.train.append("sub-99")
        fp_after = splits_fingerprint(splits)
        assert fp_before != fp_after
