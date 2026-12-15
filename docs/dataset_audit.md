# Dataset Audit — WBCIC-SHU Motor Imagery EEG

**Status: VERIFIED** — values confirmed from direct file inspection on Vulpix (2026-10-17).  
For the authoritative layout reference including the filename offset and loading conventions, see [docs/dataset_layout.md](dataset_layout.md).

## Reference

Yang et al. (2025), *A multi-day and high-quality EEG dataset for motor imagery
brain-computer interface*, Scientific Data.
https://www.nature.com/articles/s41597-025-04826-y

---

## Dataset directory (on Vulpix)

```
/home/far.silva/projects/neurobrdg/datasets/
```

---

## Known dataset properties from Yang et al. (2025)

| Property | Published value | Locally confirmed |
|---|---|---|
| Total subjects | 62 | 51 two-class, 11 three-class (paper value) |
| 2-class subjects | 51 (left/right hand MI) | ✓ confirmed — `2C_dataset_processeddata/` has 51 dirs |
| 3-class subjects | 11 (left hand/right hand/feet MI) | not in our scope |
| Sessions per subject | 3 | ✓ confirmed — 153 files / 51 subjects = 3 sessions |
| Trials per session (2C) | ~200 | ✓ confirmed — 148×200, 4×199, 1×195 |
| Trials per session (3C) | ~300 | not in our scope |
| n_channels (preprocessed) | 58 | ✓ confirmed |
| n_times (published preprocessed) | 1000 (4 s × 250 Hz) | ✓ confirmed in 2C_dataset_processeddata |
| n_times (thesis derivative) | 875 (3.5 s × 250 Hz) | ✓ confirmed in 2C_dataset_processeddata_transformed |
| Sampling rate | 250 Hz | ✓ confirmed |
| File format | `.mat` (preprocessed) | ✓ confirmed |
| Label encoding | 1-indexed integers | ✓ confirmed — {1, 2} in raw files |
| BIDS naming | `sub-XXX_ses-YY_task-motorimagery_eeg.mat` | ✓ confirmed — with filename offset for sub-011+ |

---

## Applied preprocessing (already done — do not repeat)

The `.mat` files contain data that has already been processed:

1. ECG (ch 60) and EOG (ch 61–64) channel removal → 58 channels remain
2. Re-reference to Pz
3. FIR bandpass: 0.5–40 Hz
4. Notch filter: 50 Hz
5. Epoch extraction aligned to trial cue
6. Baseline removal (pre-cue window)
7. Downsampling to 250 Hz

**Do NOT re-apply any of the above.** `preprocess.py` skips these steps entirely.
It applies only per-channel z-score normalization (fitted on training subjects only).

---

## Thesis derivative note

Some copies of this dataset use 875 time points (3.5 s) instead of 1000 (4 s).
Both 875 and 1000 are divisible by `patch_len=25`, so the transformer architecture
is compatible with either. `inspect_dataset.py` will report which version is present
locally and write the correct value to `docs/dataset_audit.md`.

---

## Model configuration implications

Once `inspect_dataset.py` confirms the exact values, update:

```yaml
# configs/model/transformer_tiny.yaml
n_channels: 58     # confirmed from paper; verify locally
n_times: 1000      # or 875 — inspect_dataset.py will confirm
patch_len: 25      # 1000/25=40 patches or 875/25=35 patches
n_classes: 2       # for 2C subjects (51 of 62)
sfreq: 250.0
```

```yaml
# configs/dataset/wbcic_shu_2c.yaml
n_channels: 58
n_times: 1000      # UPDATE if inspect_dataset.py reports 875
sfreq: 250.0
epoch_len_s: 4.0   # or 3.5 if n_times=875
n_classes: 2
```

---

## How to run the inspection on Vulpix

```bash
source ~/projects/neurobrdg/neurobrdg/bin/activate
cd ~/projects/neurobrdg
python scripts/inspect_dataset.py paths.data_raw=datasets
```

This will overwrite this file with verified values from the actual `.mat` files.

---

## Checklist

- [x] File format confirmed (.mat)
- [x] n_channels confirmed (58)
- [x] n_times confirmed (1000 in official; 875 in thesis-transformed)
- [x] n_classes confirmed (2 — `2C_dataset_processeddata`)
- [x] Label values confirmed (1-indexed, remapped to 0-indexed by loaders.py)
- [x] Subject count confirmed (51 in 2C datasets)
- [x] Session count confirmed (3 per subject)
- [x] Subject splits created (run scripts/preprocess.py)
- [x] Per-channel normalization fitted on training subjects
- [ ] First EEGNet training run approved and submitted
