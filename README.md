# NeuroBridge

Self-supervised EEG representation learning for motor-imagery brain–computer interfaces (BCI).

NeuroBridge investigates whether masked-signal-modelling pretraining helps an EEG transformer generalise to unseen subjects, and whether a small amount of few-shot calibration data can adapt it to a new user. It is built as an end-to-end ML engineering project: reproducible data pipeline, rigorous subject-level evaluation, and a real-time inference service.

> **Status:** work in progress. The data pipeline, EEGNet baseline, supervised transformer, SSL pretraining and downstream fine-tuning scripts are in place; benchmark results will be added as experiments complete. The transformer does not need to beat EEGNet — measuring where self-supervision helps, and where it does not, is the point.

## Four-second offline demo

Download or clone this repository, then open [`demo/index.html`](demo/index.html) in a browser. No installation, model download, or internet connection is needed. Load a command or abstention example, select **Reproduzir 4 s**, and adjust the confidence slider. The trace examples are **synthetic** so the portfolio demo can run without participant data.

## What the real validation showed

A frozen EEGNet evaluated on 4,799 four-second trials from eight validation participants reached **80.79% pooled balanced accuracy** on the WBCIC-SHU MAT derivatives. At the illustrative threshold of **0.75**, the replay emitted commands on **66.3%** of trials, and **8.8%** of those commands were wrong. Individual error rates among commands ranged from **0.4% to 32.0%**.

Adding a learned gate with signal descriptors did not reduce error in this comparison. The demo retains confidence-only gating. See [methods, results, and rebuild instructions](demo/README.md).

The wait is simulated, not measured system latency. There is no live EEG, new inference in the browser, device control, validated universal threshold, or independent test result.

## Approach

Four model variants are compared under identical subject-level splits and the same evaluation code:

1. **EEGNet** supervised baseline
2. **Compact transformer** trained from scratch (supervised)
3. **Transformer with SSL pretraining** (masked signal modelling), evaluated by linear probe and fine-tuning
4. **SSL transformer + few-shot subject adaptation**, with calibration subjects kept strictly disjoint from validation and test

## Experimental rigour

- **Subject-level splits only** — a subject appears in exactly one of train / validation / test / few-shot calibration, using committed split manifests
- **No leakage** — preprocessing statistics are fitted on training subjects only and applied verbatim to validation and test
- **Metrics beyond accuracy** — balanced accuracy, expected calibration error with reliability diagrams, risk–coverage curves, and predictive entropy on held-out subjects
- **Reproducibility** — global seeds from config, DVC-tracked data, MLflow logging of seed, commit hash, config snapshot and dataset version for every run

## Stack

| Concern | Choice |
|---|---|
| Modelling | PyTorch, MNE, scikit-learn |
| Config | Hydra / OmegaConf |
| Experiment tracking | MLflow |
| Data versioning | DVC |
| Serving | FastAPI + WebSockets, Pydantic schemas |
| Inference optimisation | ONNX Runtime |
| Infra | Docker |

## Repository layout

```
neurobridge/   Importable package: data, models, SSL, training, evaluation, serving
configs/       Hydra configs (model, training, evaluation, inference)
scripts/       Entry points: audit, preprocess, train, pretrain, downstream
tests/         Data-pipeline and evaluation tests
docs/          Dataset and development notes
data/          DVC-tracked; raw data is never committed
```

## Getting started

Requires Python ≥ 3.11.

```bash
pip install -e ".[dev]"        # add ".[serve]" for the inference service
python scripts/audit.py paths.data_raw=/path/to/datasets
python scripts/preprocess.py
python scripts/train.py        # EEGNet baseline / supervised transformer
python scripts/pretrain.py     # SSL pretraining (masked signal modelling)
```

All hyperparameters live in Hydra YAML under `configs/` and can be overridden on the command line, e.g. `python scripts/pretrain.py training.batch_size=16 model.n_layers=6`.

The dataset used is WBCIC-SHU (motor-imagery EEG); it is not redistributed in this repository.
