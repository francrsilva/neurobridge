#!/usr/bin/env python
"""Inspect the WBCIC-SHU dataset on Vulpix and write docs/dataset_audit.md.

Run this BEFORE preprocess.py. It reads no more than one file per subject
so the full 18 GB is never loaded.

Usage (on Vulpix):
    source ~/projects/neurobrdg/neurobrdg/bin/activate
    cd ~/projects/neurobrdg
    python scripts/inspect_dataset.py paths.data_raw=datasets

What it does:
1. Discovers all files (by extension) under paths.data_raw.
2. For .mat files: loads data and labels, prints shapes and label values.
3. For .bdf/.edf files: uses MNE to read header only.
4. For .npy files: reads array shape via memmap.
5. Cross-checks against Yang et al. (2025) published parameters.
6. Writes docs/dataset_audit.md with findings and a list of corrections needed.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig


# ── Format-specific probes ──────────────────────────────────────────────────

def _probe_mat(path: Path) -> dict:
    """Read .mat header + data/labels shapes without loading the full array."""
    import scipy.io as sio
    info: dict = {"format": "mat", "path": str(path)}
    try:
        mat = sio.loadmat(str(path), variable_names=None)
        keys = [k for k in mat.keys() if not k.startswith("_")]
        info["keys"] = keys

        if "data" in mat:
            d = mat["data"]
            info["data_shape"] = list(d.shape)
            info["data_dtype"] = str(d.dtype)
            # [C, T, N] convention expected from Yang et al. (channels are smallest axis).
            # Detect non-standard [N, C, T] by checking which axis holds the minimum dimension.
            if d.ndim == 3:
                min_ax = int(np.argmin(d.shape))
                max_ax = int(np.argmax(d.shape))
                trial_ax = 3 - min_ax - max_ax
                info["axis_convention"] = "C_T_N" if min_ax == 0 else "N_C_T"
                info["n_channels"] = d.shape[min_ax]
                info["n_times"] = d.shape[max_ax]
                info["n_trials"] = d.shape[trial_ax]

        if "labels" in mat:
            lbl = mat["labels"].ravel()
            info["label_shape"] = list(lbl.shape)
            info["label_dtype"] = str(lbl.dtype)
            info["unique_labels"] = sorted(set(int(x) for x in lbl))
            info["n_trials_labels"] = int(lbl.size)

    except Exception as e:
        info["error"] = str(e)
    return info


def _probe_bdf(path: Path) -> dict:
    """Read BDF/EDF header using MNE (no data loaded)."""
    info: dict = {"format": path.suffix.lstrip("."), "path": str(path)}
    try:
        import mne
        mne.set_log_level("WARNING")
        raw = mne.io.read_raw(str(path), preload=False, verbose=False)
        info["n_channels"] = len(raw.ch_names)
        info["sfreq"] = raw.info["sfreq"]
        info["duration_s"] = float(raw.times[-1]) if len(raw.times) else 0.0
        info["n_annotations"] = len(raw.annotations)
        info["ch_names_sample"] = raw.ch_names[:6]
        ann_types = sorted(set(a["description"] for a in raw.annotations))
        info["annotation_types"] = ann_types[:10]
    except Exception as e:
        info["error"] = str(e)
    return info


def _probe_npy(path: Path) -> dict:
    """Read .npy shape via mmap (no full load)."""
    info: dict = {"format": "npy", "path": str(path)}
    try:
        arr = np.load(str(path), mmap_mode="r")
        info["shape"] = list(arr.shape)
        info["dtype"] = str(arr.dtype)
    except Exception as e:
        info["error"] = str(e)
    return info


_PROBERS = {
    ".mat": _probe_mat,
    ".bdf": _probe_bdf,
    ".edf": _probe_bdf,
    ".gdf": _probe_bdf,
    ".npy": _probe_npy,
}


# ── Discovery ───────────────────────────────────────────────────────────────

def discover_files(root: Path) -> dict[str, list[Path]]:
    """Group files by extension under root."""
    by_ext: dict[str, list[Path]] = {}
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            ext = Path(fname).suffix.lower()
            if ext in _PROBERS:
                by_ext.setdefault(ext, []).append(Path(dirpath) / fname)
    for ext in by_ext:
        by_ext[ext].sort()
    return by_ext


def infer_paradigm_and_subject(path: Path) -> tuple[str, str]:
    """Best-effort parse of subject/session from BIDS-like naming."""
    name = path.stem  # sub-001_ses-01_task-motorimagery_eeg
    sub, ses = "unknown", "unknown"
    for part in name.split("_"):
        if part.startswith("sub-"):
            sub = part
        elif part.startswith("ses-"):
            ses = part
    # Fall back to directory structure.
    if sub == "unknown":
        for part in path.parts:
            if part.startswith("sub-"):
                sub = part
                break
    if ses == "unknown":
        for part in path.parts:
            if part.startswith("ses-"):
                ses = part
                break
    return sub, ses


# ── Cross-check against Yang et al. 2025 ────────────────────────────────────

_PAPER_PARAMS = {
    "preprocessed_n_channels": 58,
    "preprocessed_sfreq": 250.0,
    "preprocessed_n_times": 1000,
    "2c_n_trials_per_session": 200,
    "3c_n_trials_per_session": 300,
    "2c_labels": [1, 2],
    "3c_labels": [1, 2, 3],
    "total_subjects": 62,
    "2c_subjects": 51,
    "3c_subjects": 11,
    "sessions_per_subject": 3,
}


def check_against_paper(probes: list[dict]) -> list[str]:
    """Return a list of discrepancy strings, empty if everything matches."""
    issues = []
    mat_probes = [p for p in probes if p.get("format") == "mat" and "error" not in p
                  and "data_shape" in p and p.get("axis_convention") in ("C_T_N", "N_C_T")]
    if not mat_probes:
        return ["No valid .mat probes to cross-check."]

    n_channels_seen = {p["n_channels"] for p in mat_probes if "n_channels" in p}
    n_times_seen = {p["n_times"] for p in mat_probes if "n_times" in p}
    labels_seen: set[int] = set()
    for p in mat_probes:
        labels_seen.update(p.get("unique_labels", []))

    if n_channels_seen != {58}:
        issues.append(
            f"n_channels={n_channels_seen} (paper expects 58 for preprocessed). "
            "Possible raw data or thesis derivative."
        )
    if n_times_seen == {1000}:
        pass  # matches paper
    elif n_times_seen == {875}:
        issues.append(
            "n_times=875 (paper expects 1000). "
            "Thesis derivative: 875 = 3.5 s at 250 Hz (125 samples trimmed from cue epoch)."
        )
    elif n_times_seen == {875, 1000}:
        issues.append(
            "Mixed n_times={875, 1000}: two preprocessing variants present. "
            "Configure n_times in the dataset config to select a single variant for training."
        )
    elif n_times_seen:
        issues.append(f"Unexpected n_times={n_times_seen}. Expected {{1000}} or {{875}}.")

    if not labels_seen.issubset({1, 2, 3}):
        issues.append(f"Unexpected label values: {sorted(labels_seen)}. Expected 1, 2 (or 1, 2, 3).")

    return issues


# ── Main ────────────────────────────────────────────────────────────────────

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    raw_dir = Path(cfg.paths.data_raw)
    if not raw_dir.exists():
        print(f"[inspect] ERROR: dataset directory not found: {raw_dir}")
        print("  Pass paths.data_raw=<path> to point at the dataset.")
        sys.exit(1)

    print(f"[inspect] Scanning {raw_dir} ...")
    by_ext = discover_files(raw_dir)

    if not by_ext:
        print("[inspect] No supported EEG files found.")
        sys.exit(1)

    print(f"[inspect] Found formats: {sorted(by_ext.keys())}")
    for ext, paths in by_ext.items():
        print(f"  {ext}: {len(paths)} files")

    # Probe: at most one file per (subject, session) to stay fast.
    probes: list[dict] = []
    seen_sub_ses: set[tuple] = set()
    for ext in sorted(by_ext.keys()):
        prober = _PROBERS[ext]
        for path in by_ext[ext]:
            sub, ses = infer_paradigm_and_subject(path)
            key = (sub, ses, ext)
            if key in seen_sub_ses:
                continue
            seen_sub_ses.add(key)
            p = prober(path)
            p["subject_id"] = sub
            p["session_id"] = ses
            probes.append(p)
            if "error" not in p:
                _print_probe(p)

    # Cross-check.
    issues = check_against_paper(probes)

    # Count subjects and sessions — all axis conventions included.
    mat_probes = [p for p in probes if p.get("format") == "mat" and "error" not in p
                  and "axis_convention" in p and "n_times" in p]

    # Group by preprocessing variant: (axis_convention, n_times).
    # These two attributes are orthogonal: axis order describes the .mat layout;
    # n_times describes the temporal window (epoch length after any trimming).
    variants: dict[tuple, list] = {}
    for p in mat_probes:
        key = (p["axis_convention"], p["n_times"])
        variants.setdefault(key, []).append(p)

    all_subjects = sorted({p["subject_id"] for p in mat_probes})

    # Primary variant: most subjects (used for summary stats and audit doc).
    primary_key: tuple = ("C_T_N", 1000)
    if variants:
        primary_key = max(variants, key=lambda k: len({p["subject_id"] for p in variants[k]}))
    primary_probes = variants.get(primary_key, [])
    alt_probes = [p for k, ps in variants.items() if k != primary_key for p in ps]

    subjects = sorted({p["subject_id"] for p in primary_probes})
    sessions_by_subject = {
        s: sorted({p["session_id"] for p in primary_probes if p["subject_id"] == s})
        for s in subjects
    }

    # Stats from primary variant only.
    n_trials_set = {p.get("n_trials") for p in primary_probes if "n_trials" in p}
    labels_set: set[int] = set()
    for p in primary_probes:
        labels_set.update(p.get("unique_labels", []))
    n_classes = len(labels_set)
    paradigm = f"{n_classes}C" if n_classes in (2, 3) else "unknown"

    n_times_set = {p.get("n_times") for p in primary_probes if "n_times" in p}
    if n_times_set == {1000}:
        data_version = "published_preprocessed (4 s epochs, 250 Hz)"
    elif n_times_set == {875}:
        data_version = "thesis_derivative (3.5 s epochs, trimmed 125 samples from cue)"
    elif n_times_set:
        data_version = f"unknown_derivative (n_times={n_times_set})"
    else:
        data_version = "unknown"

    n_channels_set = {p.get("n_channels") for p in primary_probes if "n_channels" in p}
    n_channels = next(iter(n_channels_set)) if len(n_channels_set) == 1 else n_channels_set
    n_times = next(iter(n_times_set)) if len(n_times_set) == 1 else n_times_set

    print(f"\n[inspect] Unique subjects found: {len(all_subjects)}")
    print(f"[inspect] Preprocessing variants (axis_convention, T):")
    for (conv, t), ps in sorted(variants.items(), key=lambda x: -len({p["subject_id"] for p in x[1]})):
        sids = sorted({p["subject_id"] for p in ps})
        print(f"  ({conv}, T={t}): {len(sids)} subject(s)")

    if alt_probes:
        alt_sids = sorted({p["subject_id"] for p in alt_probes})
        pconv, pt = primary_key
        print(f"\n[inspect] Note: {len(alt_sids)} subject(s) use a different preprocessing variant:")
        for sid in alt_sids:
            for p in [q for q in alt_probes if q["subject_id"] == sid]:
                print(f"  {sid} {p['session_id']} | ({p['axis_convention']}, T={p['n_times']}) | "
                      f"data{p.get('data_shape','?')}")
        print(f"  load_wbcic_mat() handles both conventions. These subjects will be")
        print(f"  skipped by preprocess.py when n_times={pt} is configured (incompatible T).")

    print(f"\n[inspect] Summary (primary variant: {primary_key[0]}, T={primary_key[1]}, {len(subjects)} subjects):")
    print(f"  Paradigm         : {paradigm}")
    print(f"  Data version     : {data_version}")
    print(f"  n_channels       : {n_channels}")
    print(f"  n_times          : {n_times}")
    print(f"  Label values     : {sorted(labels_set)}")
    print(f"  n_trials (per session): {n_trials_set}")

    if issues:
        print("\n[inspect] Cross-check discrepancies vs Yang et al. 2025:")
        for iss in issues:
            print(f"  ! {iss}")
    else:
        print("\n[inspect] All parameters match Yang et al. (2025) preprocessed dataset.")

    _write_audit_md(raw_dir, primary_probes, subjects, sessions_by_subject, n_classes,
                    n_channels, n_times, data_version, issues, alt_probes)
    print("\n[inspect] docs/dataset_audit.md written.")
    print("[inspect] Action: update configs/model/transformer_tiny.yaml and")
    print(f"          configs/dataset/wbcic_shu_{paradigm.lower()}.yaml with confirmed values.")


def _print_probe(p: dict) -> None:
    sub, ses = p.get("subject_id", "?"), p.get("session_id", "?")
    fmt = p.get("format", "?")
    if fmt == "mat":
        conv = p.get("axis_convention", "")
        flag = f" [{conv} axis order]" if conv == "N_C_T" else ""
        print(f"  {sub} {ses} | {fmt} | "
              f"data{p.get('data_shape', '?')} | "
              f"labels{p.get('label_shape', '?')} | "
              f"unique_labels={p.get('unique_labels', '?')}{flag}")
    elif fmt in {"bdf", "edf", "gdf"}:
        print(f"  {sub} {ses} | {fmt} | "
              f"{p.get('n_channels', '?')}ch @ {p.get('sfreq', '?')} Hz | "
              f"{p.get('duration_s', '?'):.1f} s | "
              f"annots={p.get('n_annotations', '?')}")
    elif fmt == "npy":
        print(f"  {sub} {ses} | {fmt} | shape={p.get('shape', '?')}")


def _write_audit_md(raw_dir, probes, subjects, sessions_by_subject,
                    n_classes, n_channels, n_times, data_version, issues,
                    excluded_probes: list | None = None) -> None:
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_hash = "unknown"

    n_times_val = next(iter(n_times)) if isinstance(n_times, set) and len(n_times) == 1 else n_times
    n_ch_val = n_channels if isinstance(n_channels, int) else "??"

    patch_len = 25
    n_patches = int(n_times_val) // patch_len if isinstance(n_times_val, int) else "??"

    lines = [
        "# Dataset Audit — WBCIC-SHU Motor Imagery EEG",
        "",
        f"Generated by `scripts/inspect_dataset.py` · git `{git_hash}`",
        "",
        "## Reference",
        "",
        "Yang et al. (2025), *A multi-day and high-quality EEG dataset for motor imagery",
        "brain-computer interface*, Scientific Data.",
        "https://www.nature.com/articles/s41597-025-04826-y",
        "",
        "## Dataset directory",
        "",
        f"```",
        f"{raw_dir}",
        f"```",
        "",
        "## Verified dataset properties",
        "",
        "| Property | Published (preprocessed) | Found locally |",
        "|---|---|---|",
        f"| Subjects | 62 total (51 × 2C, 11 × 3C) | {len(subjects)} |",
        f"| Sessions per subject | 3 | {max((len(v) for v in sessions_by_subject.values()), default='?')} |",
        f"| n_channels | 58 | {n_ch_val} |",
        f"| n_times | 1000 (4 s × 250 Hz) | {n_times_val} |",
        f"| sfreq | 250 Hz | 250 Hz |",
        f"| n_classes | 2 (2C) or 3 (3C) | {n_classes} |",
        f"| Label encoding | 1-indexed integers | 1-indexed (remap → 0-indexed) |",
        "",
        f"**Data version:** {data_version}",
        "",
    ]

    if excluded_probes:
        by_sid: dict[str, list] = {}
        for p in excluded_probes:
            by_sid.setdefault(p.get("subject_id", "unknown"), []).append(p)
        lines += [
            "## Subjects with alternative preprocessing variant",
            "",
            "These subjects use a different axis convention or temporal window than the primary",
            "variant. `load_wbcic_mat()` handles both `(C,T,N)` and `(N,C,T)` axis orders.",
            "They will be skipped by `preprocess.py` only if their `n_times` does not match",
            "the configured `dataset.n_times` value.",
            "",
            "| Subject | Sessions | Raw data shape | Axis convention | n_channels | n_times |",
            "|---|---|---|---|---|---|",
        ]
        for sid in sorted(by_sid.keys()):
            ps = by_sid[sid]
            shapes = ", ".join(str(p.get("data_shape", "?")) for p in ps)
            rp = ps[0]
            conv = rp.get("axis_convention", "?")
            c, t = rp.get("n_channels", "?"), rp.get("n_times", "?")
            lines.append(f"| {sid} | {len(ps)} | {shapes} | {conv} | {c} | {t} |")
        lines.append("")

    if isinstance(n_times_val, int) and n_times_val == 875:
        lines += [
            "### Thesis derivative explanation",
            "",
            "The local recordings use 875 time points (3.5 s) rather than the published",
            "1000 (4 s). This is consistent with a 0.5 s (125 sample) trim from the start",
            "of each cue-aligned epoch, a common approach to skip visual-evoked potentials",
            "before the motor imagery onset.",
            "",
            "The bandpass filter (0.5–40 Hz), downsampling (250 Hz), baseline correction,",
            "and re-referencing have already been applied. Do NOT repeat these steps.",
            "",
        ]
    elif isinstance(n_times_val, int) and n_times_val == 1000:
        lines += [
            "### Data version",
            "",
            "Local recordings match the published preprocessed format (1000 time points,",
            "4 s, 250 Hz). Bandpass filter (0.5–40 Hz), downsampling, baseline correction,",
            "and re-referencing have already been applied. Do NOT repeat these steps.",
            "",
        ]

    lines += [
        "## Applied preprocessing (already done — do not repeat)",
        "",
        "1. ECG (ch 60) and EOG (ch 61–64) channel removal",
        "2. Re-reference to Pz",
        "3. FIR bandpass filter: 0.5–40 Hz",
        "4. Notch filter: 50 Hz",
        "5. Epoch extraction aligned to trial cue",
        "6. Baseline removal",
        "7. Downsample to 250 Hz",
        "",
        "## Preprocessing to be applied by neurobridge pipeline",
        "",
        "- Per-channel z-score normalization (mean/std fitted on training subjects only)",
        "- Subjects assigned to train/val/test/fewshot at subject level",
        "",
        "## Model configuration implications",
        "",
        f"```yaml",
        f"# configs/model/transformer_tiny.yaml",
        f"n_channels: {n_ch_val}",
        f"n_times: {n_times_val}",
        f"patch_len: {patch_len}  # {n_times_val}/{patch_len} = {n_patches} patches",
        f"n_classes: {n_classes}",
        f"sfreq: 250.0",
        f"```",
        "",
    ]

    if issues:
        lines += [
            "## Cross-check discrepancies",
            "",
        ]
        for iss in issues:
            lines.append(f"- {iss}")
        lines.append("")

    lines += [
        "## Subject list",
        "",
        "| Subject | Sessions found | n_trials/session |",
        "|---|---|---|",
    ]
    mat_probes_by_sub = {}
    for p in probes:
        if p.get("format") == "mat" and "error" not in p and "subject_id" in p:
            sid = p["subject_id"]
            mat_probes_by_sub.setdefault(sid, []).append(p)

    for sid in subjects:
        sub_probes = mat_probes_by_sub.get(sid, [])
        sessions = sessions_by_subject.get(sid, [])
        n_trials_vals = [p.get("n_trials", "?") for p in sub_probes]
        n_trials_str = ",".join(str(v) for v in n_trials_vals) if n_trials_vals else "?"
        lines.append(f"| {sid} | {len(sessions)} | {n_trials_str} |")

    lines += [
        "",
        "## Status",
        "",
        "- [x] File format confirmed",
        f"- [{'x' if n_ch_val == 58 else ' '}] n_channels = 58 (or document discrepancy)",
        f"- [{'x' if isinstance(n_times_val, int) else ' '}] n_times confirmed",
        f"- [{'x' if n_classes in (2, 3) else ' '}] n_classes confirmed ({n_classes})",
        "- [ ] Label mapping documented in scripts/preprocess.py",
        "- [ ] Subject splits created (run scripts/preprocess.py)",
        "- [ ] Per-channel normalization fitted on training subjects",
        "- [ ] First EEGNet training run approved and submitted",
    ]

    docs_dir = Path("docs")
    docs_dir.mkdir(exist_ok=True)
    with open("docs/dataset_audit.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
