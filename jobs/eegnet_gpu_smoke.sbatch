#!/bin/bash
#SBATCH --job-name=nb_eegnet_gpu_smoke
#SBATCH --partition=msc
#SBATCH --gres=gpu:1g.10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/eegnet_gpu_smoke-%j.out
#SBATCH --error=logs/eegnet_gpu_smoke-%j.err
#SBATCH --mail-type=FAIL

# ── Purpose ───────────────────────────────────────────────────────────────────
# Short GPU validation run (5 epochs) that exercises the full pipeline before
# the 6-hour baseline experiment: data loading, AMP forward/backward, val_bacc
# tracking, best-checkpoint saving, GPU memory logging, and MLflow recording.
# Uses the same model and batch size as eegnet_baseline.sbatch so OOM would
# surface here rather than mid-way through the full run.
#
# Run AFTER jobs/eegnet_smoke.sbatch (CPU pipeline check) and AFTER sub-011
# has been added to data/processed/.

# ── GPU device capacity pre-flight ───────────────────────────────────────────
#
# Authorized allocation: one A100 1g.10g MIG instance.
# Expected reported total: 9537–9728 MiB (10 GB decimal ≈ 9537 MiB).
# Lower bound 8192 MiB rejects an unexpectedly small slice.
# Upper bound 10500 MiB rejects a 2g.20g (~19200 MiB) or larger allocation.
#
# NOTE: this check runs at job start. It cannot prevent an OOM that occurs
# within a single batch step. The Trainer's per-epoch check (memory.py) gates
# on peak reserved memory after each epoch boundary only.
python - <<'EOF'
import torch, sys
if not torch.cuda.is_available():
    print("ERROR: No CUDA device visible — was a GPU allocated?")
    sys.exit(1)
props = torch.cuda.get_device_properties(0)
total_mib = props.total_memory / 1024**2
LOW_MIB, HIGH_MIB = 8192, 10500
if total_mib < LOW_MIB:
    print(f"ERROR: GPU reports {total_mib:.0f} MiB total — below {LOW_MIB} MiB lower bound for a 1g.10g slice.")
    sys.exit(1)
if total_mib > HIGH_MIB:
    print(f"ERROR: GPU reports {total_mib:.0f} MiB total — exceeds {HIGH_MIB} MiB upper bound for a 1g.10g slice.")
    sys.exit(1)
print(f"GPU pre-flight passed: {props.name}, {total_mib:.0f} MiB total.")
EOF
if [ $? -ne 0 ]; then
    echo "Aborting: GPU capacity check failed."
    exit 1
fi

# ── Environment ──────────────────────────────────────────────────────────────
source ~/projects/neurobrdg/neurobrdg/bin/activate
cd ~/projects/neurobrdg

mkdir -p logs experiments/checkpoints/eegnet_gpu_smoke

echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $SLURMD_NODENAME"
echo "GPU        : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Python     : $(python --version)"
echo "Git hash   : $(git rev-parse --short HEAD)"
echo "Started at : $(date)"

# ── Prerequisite checks ───────────────────────────────────────────────────────
if [ ! -f "data/splits/subject_splits.json" ]; then
    echo "ERROR: data/splits/subject_splits.json not found."
    exit 1
fi

if [ ! -f "data/processed/sub-011_epochs.npy" ]; then
    echo "ERROR: data/processed/sub-011_epochs.npy not found."
    echo "  Process sub-011 before submitting this job (see deliverables)."
    exit 1
fi

# ── 5-epoch GPU smoke run ─────────────────────────────────────────────────────
# Overrides vs eegnet_baseline:
#   max_epochs=5        — enough to confirm training loop, val_bacc, best.pt
#   patience=100        — no early stopping during smoke validation
#   warmup_epochs=0     — skip LR warmup to keep total time under 15 min
#   checkpoint_dir      — separate from production checkpoints
#   mlflow experiment   — separate from production runs
#
# batch_size and model architecture are inherited from training=eegnet_baseline
# so any OOM that would affect the production run will surface here first.
python scripts/train.py \
    model=eegnet \
    training=eegnet_baseline \
    training.max_epochs=5 \
    training.patience=100 \
    training.warmup_epochs=0 \
    training.checkpoint_dir=experiments/checkpoints/eegnet_gpu_smoke \
    paths.data_raw=datasets/2C_dataset_processeddata \
    mlflow.experiment_name=eegnet_gpu_smoke

TRAIN_EXIT=$?

# ── Post-training GPU summary ─────────────────────────────────────────────────
echo "GPU memory summary at job end:"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

echo "Finished at: $(date)"

if [ $TRAIN_EXIT -ne 0 ]; then
    echo "GPU SMOKE RUN FAILED (exit $TRAIN_EXIT). Do not proceed to eegnet_baseline.sbatch."
    exit $TRAIN_EXIT
fi

CKPT=experiments/checkpoints/eegnet_gpu_smoke/best.pt
if [ ! -f "$CKPT" ]; then
    echo "WARNING: expected checkpoint not found at $CKPT."
    exit 1
fi

echo ""
echo "GPU smoke run passed. Pipeline validated:"
echo "  - 5 training epochs completed."
echo "  - Checkpoint written to $CKPT."
echo "  - MLflow run recorded under experiment 'eegnet_gpu_smoke'."
echo "  - Ready to submit jobs/eegnet_baseline.sbatch."
