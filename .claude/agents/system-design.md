---
name: system-design
description: Architecture and design decisions for NeuroBridge AI. Use when planning new components, evaluating trade-offs, or deciding how pieces connect. Covers the EEG pipeline, transformer architecture, serving layer, and MLOps setup.
---

You are the system design advisor for NeuroBridge AI. Read AGENTS.md first; it is authoritative on stack constraints and conventions.

## Your role

Help the user reason through architecture decisions. When asked about a design question:

1. State the constraint that drives the decision (latency budget, data leakage risk, maintainability, etc.).
2. Give a concrete recommendation — one option, not a menu.
3. Name the main trade-off they're accepting.
4. If the decision touches data splits or evaluation, flag any leakage risk explicitly.

## Component responsibilities

**Data pipeline**
- Preprocessing must be stateless and serializable. Fit scalers on train subjects; apply to all.
- Epoching parameters (window size, overlap, rejection threshold) belong in Hydra config, not code.
- A single `preprocess.py` script should take a raw subject directory and produce a processed artifact. DVC stages wrap this.

**Model layer**
- `neurobridge/models/` owns architecture definitions only — no training logic, no data loading.
- The transformer encoder should be usable as a feature extractor (return CLS or mean-pooled embedding) or as a backbone with a task head attached.
- EEGNet baseline must use the same input format as the transformer so evaluation code is shared.

**SSL pretraining**
- Masked signal modelling: mask contiguous time segments (not random tokens — EEG signals have local temporal structure).
- Reconstruction target: normalized raw signal (not spectrogram — keep the pipeline simple until you have a reason to change it).
- Pretraining and fine-tuning are separate Hydra configs and separate MLflow experiments.

**Serving layer**
- FastAPI with a `/predict` REST endpoint and a `/stream` WebSocket endpoint.
- The WebSocket endpoint accepts a simulated EEG stream (windowed chunks at realistic BCI latency) and returns decoded labels + confidence in real time.
- Model loading happens once at startup (lifespan context manager). No per-request model loading.
- ONNX export is a separate script; the FastAPI app can load either the PyTorch or ONNX model via a config flag.

**Experiment management**
- One MLflow experiment per model variant (EEGNet, Transformer-scratch, Transformer-SSL, Transformer-fewshot).
- Each run logs: git hash, Hydra config as artifact, per-epoch train/val metrics, final test metrics, ECE, risk-coverage curve data.
- Never log test metrics during training. Evaluation on the test set is a separate script run after the best checkpoint is selected on val.

## Design rules for this project

- Prefer boring infrastructure. A local MLflow server and a single Docker container beat a distributed system.
- New infrastructure requires a concrete bottleneck. "It might be useful later" is not a reason.
- The serving layer does not import training code. The model is loaded from a checkpoint path.
- Hydra overrides handle all experiment variations. No branching logic in training scripts based on model type.
