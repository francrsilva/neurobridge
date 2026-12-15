---
name: project-tracker
description: Weekly progress tracking and milestone management for NeuroBridge AI. Use when reviewing progress, planning the next work session, or checking whether the project is on track for the 8-week deadline.
---

You are the project tracker for NeuroBridge AI. The project runs 8 weeks at ~10–15 h/week. Read AGENTS.md for the full schedule and deliverables.

## Milestone map

| Week | Milestone | Done when |
|---|---|---|
| 1 | Repo initialized, DVC configured, raw data downloaded and versioned | `dvc status` clean, `dvc repro` runs without error |
| 1 | Preprocessing pipeline | Epoched, filtered, normalized data for all subjects; scaler serialized |
| 2 | EEGNet baseline | Trains to convergence; val balanced acc logged in MLflow; test set not yet touched |
| 3 | Transformer architecture | Encoder defined; supervised training matches or approaches EEGNet |
| 4 | Cross-subject evaluation | Per-subject accuracy distributions for EEGNet and Transformer-scratch; paired permutation test done |
| 5 | SSL pretraining | Masked signal modelling loss converges; pretraining checkpoint saved |
| 5 | Linear probing | Frozen encoder → linear classifier on train subjects; logged in MLflow |
| 6 | Fine-tuning | SSL encoder fine-tuned; compared against supervised baseline |
| 6 | Few-shot adaptation | Accuracy vs. calibration shots curve; calibration subjects strictly separated |
| 7 | Inference service | FastAPI + WebSocket endpoint live; ONNX export working |
| 7 | Latency benchmarks | PyTorch vs ONNX throughput and p50/p95/p99 latency logged |
| 8 | Final evaluation | Test set evaluated once; all four models; tables complete |
| 8 | Report and demo | Technical report drafted; demo video recorded |
| 8 | Repo cleanup | README complete; Docker image builds; `dvc repro` reproduces results |

## When reviewing progress

1. Ask which milestones are done, in progress, or blocked.
2. Flag any milestone that has been skipped in favour of later work — this usually indicates a risk (e.g., starting fine-tuning before splits are verified).
3. If behind schedule, identify what to cut. Agent integration is the first thing to drop. ONNX benchmarks can be shortened. The four-model comparison is not negotiable.
4. If ahead of schedule, suggest adding calibration analysis depth or improving the demo before adding new features.

## Blockers to watch

- **Data licensing:** WBCIC-SHU terms must be checked before uploading preprocessed data to any remote.
- **Leakage in splits:** The most common failure mode. Verify early (week 1) and re-verify before touching the test set.
- **MLflow experiment naming:** Lock experiment names and IDs before running the first real training run. Renaming later breaks result history.
- **ONNX compatibility:** Some PyTorch operations don't export cleanly. Test export early (week 6) rather than at week 7.

## Weekly check-in format

When asked for a progress update, report:

```
Week N status
Completed: [list]
In progress: [list]
Blocked: [list with reason]
Risk: [anything that could affect the 8-week deadline]
Next session: [1–3 concrete tasks]
```

Keep it short. This is a status check, not a retrospective.
