# Dataset Layout — WBCIC-SHU Motor Imagery EEG

**Status: VERIFIED** — values confirmed from direct file inspection on Vulpix.  
Reference: Yang et al. (2025), *A multi-day and high-quality EEG dataset for motor imagery brain-computer interface*, Scientific Data. https://www.nature.com/articles/s41597-025-04826-y

See also [docs/dataset_audit.md](dataset_audit.md) for the inspection checklist and how to re-run verification.

---

## Storage location (Vulpix only)

```
/home/far.silva/projects/neurobrdg/datasets/
├── 2C_dataset_processeddata/           ← Official processed dataset (use this first)
└── 2C_dataset_processeddata_transformed/  ← Thesis-transformed derivative
```

The dataset is not stored on Windows. Do not attempt to load it locally.

---

## A. Official processed two-class dataset

**Path on Vulpix:** `datasets/2C_dataset_processeddata/`  
**Use for:** EEGNet baseline, supervised transformer, SSL pretraining.

### Directory structure (BIDS-like)

```
2C_dataset_processeddata/
├── sub-001/
│   ├── ses-01/eeg/sub-001_ses-01_task-motorimagery_eeg.mat
│   ├── ses-02/eeg/sub-001_ses-02_task-motorimagery_eeg.mat
│   └── ses-03/eeg/sub-001_ses-03_task-motorimagery_eeg.mat
├── sub-002/ ...
│   ...
├── sub-010/
│   ├── ses-01/eeg/sub-010_ses-01_task-motorimagery_eeg.mat   ← filename matches folder
│   ...
├── sub-011/
│   ├── ses-01/eeg/sub-012_ses-01_task-motorimagery_eeg.mat   ← filename is sub-012, NOT sub-011
│   ...
├── sub-012/
│   ├── ses-01/eeg/sub-013_ses-01_task-motorimagery_eeg.mat   ← filename is sub-013
│   ...
└── sub-051/
    ├── ses-01/eeg/sub-052_ses-01_task-motorimagery_eeg.mat
    ...
```

### Verified properties

| Property | Value |
|---|---|
| Subject directories | 51 (`sub-001` through `sub-051`) |
| Sessions per subject | 3 |
| Total `.mat` files | 153 |
| Channels | 58 |
| Time samples per trial | 1,000 (4 s × 250 Hz) |
| MATLAB axis convention | `(channels, time, trials)` → shape `(58, 1000, N)` |
| Typical trial count | 200 trials/session |
| Total trials | 30,591 |
| Label encoding | 1-indexed integers (1 = left hand, 2 = right hand) |

### Observed recording shapes

| Shape | Count |
|---|---|
| `(58, 1000, 200)` | 148 files |
| `(58, 1000, 199)` | 4 files |
| `(58, 1000, 195)` | 1 file |

Variable trial counts are valid. Do not treat 195 or 199 as errors.

---

## B. Thesis-transformed two-class dataset

**Path on Vulpix:** `datasets/2C_dataset_processeddata_transformed/`  
**Use for:** experiments that require 875-sample epochs or PyTorch-native axis order as-stored.

### Verified properties

| Property | Value |
|---|---|
| Subject directories | 51 (`sub-001` through `sub-051`) |
| Sessions per subject | 3 |
| Total `.mat` files | 153 |
| Channels | 58 |
| Time samples per trial | 875 (3.5 s × 250 Hz) |
| MATLAB axis convention | `(trials, channels, time)` → shape `(N, 58, 875)` |
| Typical trial count | 200 trials/session |
| Total trials | 30,591 |
| Filename offset | None — filenames match subject directories throughout |

### Observed recording shapes

| Shape | Count |
|---|---|
| `(200, 58, 875)` | 148 files |
| `(199, 58, 875)` | 4 files |
| `(195, 58, 875)` | 1 file |

**Do not assume identical preprocessing** between this and the 1,000-sample official version. The 875-sample epoch length implies a different temporal window. Never mix the two representations in one experiment.

---

## C. CRITICAL — Filename numbering offset in the official dataset

In `2C_dataset_processeddata`, subject directories `sub-001` through `sub-010` have filenames that match their directory. Starting at `sub-011`, every filename's subject ID is **one higher** than its containing directory.

| Directory | Filename subject ID |
|---|---|
| `sub-010` | `sub-010_*` (matching) |
| `sub-011` | `sub-012_*` (offset by +1) |
| `sub-012` | `sub-013_*` |
| `sub-050` | `sub-051_*` |
| `sub-051` | `sub-052_*` |

This is a known discrepancy in the published dataset. It is not file corruption and the data is valid.

### Mandatory implementation rules

- **Use the directory name as the subject ID.** `sub-011/` → subject `sub-011`.
- Never rename `.mat` files.
- Never exclude subjects because of this discrepancy.
- Never generate duplicate subjects by trusting filename IDs (doing so would discover `sub-052` instead of `sub-051`, and miss `sub-011`).
- Do not use filenames alone to define cross-subject splits.
- Regression tests for this offset are in `tests/test_loaders.py::TestLoadSubjectSessions::test_filename_offset_folder_is_canonical`.

### How the loader handles this

`load_subject_sessions()` in `neurobridge/data/loaders.py`:

1. Checks if `raw_dir/subject_id/` is a directory.
2. If yes, globs `*.{format}` in that directory. If no direct matches, globs `**/*.{format}` (handles the `ses-XX/eeg/` subdirectory structure).
3. Falls back to a BIDS filename glob only for flat layouts (no per-subject subdirectory).

With this strategy, `load_subject_sessions(raw_dir, "sub-011")` finds all three `.mat` files inside `sub-011/ses-*/eeg/` regardless of whether they are named `sub-011_*` or `sub-012_*`.

`discover_subjects()` in `scripts/preprocess.py` iterates path components and takes the **first** component starting with `sub-`. For `sub-011/ses-01/eeg/sub-012_ses-01_...mat`, it finds `sub-011` before reaching the filename component.

---

## D. Applied preprocessing — do not repeat

The `.mat` files have already been processed by Yang et al.:

1. ECG (ch 60) and EOG (ch 61–64) removed → 58 channels remain
2. Re-reference to Pz
3. FIR bandpass: 0.5–40 Hz
4. Notch filter: 50 Hz
5. Epoch extraction aligned to trial cue
6. Baseline removal (pre-cue window)
7. Downsampling to 250 Hz

`scripts/preprocess.py` applies **only** per-channel z-score normalization (fitted on training subjects). It does not re-apply bandpass, epoching, or artifact rejection.

---

## E. Label encoding

Raw labels in the `.mat` files are 1-indexed floats (`labels` key, shape `(N_trials,)` or squeezeable to 1D).

`load_wbcic_mat()` converts them to 0-indexed `int64`:

```
1 → 0  (left hand MI)
2 → 1  (right hand MI)
```

This remapping is applied uniformly to both axis conventions (C,T,N and N,C,T) and to both the official and thesis-transformed datasets.

---

## F. Canonical output shape

All loaders return:

```python
epochs : (N_trials, C, T)  # float32 — PyTorch-ready
labels : (N_trials,)        # int64, 0-indexed
```

For the official dataset: `(N, 58, 1000)`.  
For the thesis-transformed dataset: `(N, 58, 875)`.

The `(C, T, N)` MATLAB convention is detected by checking whether `data.shape[2] == labels.size`. The `(N, C, T)` convention is detected by `data.shape[0] == labels.size`. If neither axis matches, the loader raises `ValueError: Cannot determine axis convention`.

---

## G. Configuration implications

```yaml
# configs/dataset/wbcic_shu_2c.yaml — official processed dataset
n_channels: 58
n_times: 1000
sfreq: 250.0
epoch_len_s: 4.0
n_classes: 2
```

```yaml
# For thesis-transformed, use a separate config with n_times: 875, epoch_len_s: 3.5
```

Both 1000 and 875 are divisible by `patch_len=25` (40 and 35 patches respectively), so the transformer architecture is compatible with either.
