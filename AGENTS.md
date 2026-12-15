# NeuroBridge AI — Agent Context

## Project

End-to-end BCI prototype: self-supervised EEG transformer, cross-subject generalization, few-shot adaptation, real-time inference service. 8-week timeline at 10–15 h/week.

**Career target:** Founding ML Engineer at Noïa Labs. Every decision should reflect production-grade ML engineering, not academic prototyping.

---

## Repository Layout

```
neurobridge/
├── data/              # DVC-tracked; never committed raw
│   ├── raw/           # WBCIC-SHU as downloaded
│   ├── processed/     # Epoched, bandpass-filtered, normalized
│   └── splits/        # Subject-level train/val/test/fewshot manifests
├── configs/           # Hydra configs (model, training, eval, inference)
├── neurobridge/       # Importable package
│   ├── data/          # Dataset classes, preprocessing transforms
│   ├── models/        # EEGNet baseline, transformer encoder, heads
│   ├── ssl/           # Masked signal modelling pretraining
│   ├── training/      # Trainers, loss functions, schedulers
│   ├── evaluation/    # Metrics, calibration, risk-coverage, probing
│   ├── serving/       # FastAPI app, WebSocket stream, Pydantic schemas
│   └── agents/        # Optional LLM tool-calling integration
├── scripts/           # Entry points: preprocess.py, train.py, eval.py, serve.py
├── experiments/       # MLflow artifacts, run configs (gitignored large files)
├── notebooks/         # Exploratory only; no pipeline logic lives here
├── docker/            # Dockerfile, docker-compose
├── tests/
└── docs/
```

---

## Experimental Conventions — Non-Negotiable

### Data splits
- Subject-level splits only. A subject appears in exactly one of: train / val / test / fewshot-calibration.
- Split manifests live in `data/splits/` and are committed. The same manifest is used for every run.
- Few-shot calibration data is drawn exclusively from the designated calibration subjects. It never overlaps with val or test.
- Preprocessing is fitted on training subjects only. Scalers, bandpass parameters, and channel stats are serialized and applied verbatim to val/test.

### Reproducibility
- Every run sets a global seed (numpy, torch, random) from the Hydra config.
- DVC tracks raw and processed data. A `dvc repro` must reconstruct any result from scratch.
- MLflow logs: seed, git commit hash, Hydra config snapshot, dataset version, all metrics per epoch.

### Evaluation
- Primary metric: balanced accuracy (motor imagery classes are roughly balanced but verify per dataset).
- Calibration: Expected Calibration Error (ECE) and reliability diagram.
- Risk-coverage: selective prediction curve at coverage thresholds [100%, 90%, 80%, 70%].
- Uncertainty: predictive entropy for held-out subjects.
- Statistical testing: paired permutation test across subjects when comparing models. No bare p-values without effect size.

### Model comparison order
1. EEGNet supervised baseline
2. Compact transformer trained from scratch (supervised)
3. Same transformer with SSL pretraining (linear probe, then fine-tuned)
4. SSL transformer + few-shot subject adaptation

Each model uses identical subject splits and the same evaluation code.

---

## Stack Constraints

| Concern | Choice | Notes |
|---|---|---|
| Config | Hydra | All hyperparameters in YAML; no argparse |
| Tracking | MLflow | Local server first; no remote until needed |
| Data versioning | DVC | Git-tracked metadata; remote optional |
| Serving | FastAPI + WebSockets | Async; Pydantic v2 schemas |
| Optimization | ONNX Runtime | Benchmark after correctness is verified |
| Infra | Docker | Single container for inference service |

No Weights & Biases, no Ray Tune, no Kubernetes — not yet. Add infrastructure only when a concrete bottleneck requires it.

---

## Code Conventions

- Package: `neurobridge`. All pipeline code is importable; scripts are thin wrappers.
- Type hints on all public functions. Pydantic models for data contracts at API boundaries.
- No comments explaining what the code does. Comments only for non-obvious constraints (e.g., why a specific normalization order, a known numerical instability, a dataset-specific quirk).
- Tests for data pipeline and evaluation logic. Training loop tests are smoke tests only (2 steps, tiny model).
- Notebooks for exploration; if a notebook result matters, it gets extracted into a script or module.

---

## Priorities by Week

| Week | Focus |
|---|---|
| 1–2 | Data pipeline, preprocessing, EEGNet baseline |
| 3–4 | Transformer architecture, supervised training |
| 5 | SSL pretraining (masked signal modelling) |
| 6 | Linear probing, fine-tuning, few-shot adaptation |
| 7 | Inference service, ONNX export, latency benchmarks |
| 8 | Evaluation tables, report, demo video, cleanup |

Agent integration is optional and only if week 7 completes early.

---

## What Success Looks Like

A reproducible investigation of self-supervised EEG representations with:
- Quantified generalization across unseen subjects
- Demonstrated few-shot adaptation with explicit calibration separation
- A functioning containerized inference service with measured latency
- An honest comparison across the four model variants

The transformer does not need to beat EEGNet. Rigorous evaluation of where SSL helps and where it does not is the result.
