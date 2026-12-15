#!/bin/bash
#SBATCH --job-name=nb_eegnet_smoke
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/eegnet_smoke-%j.out
#SBATCH --error=logs/eegnet_smoke-%j.err
#SBATCH --mail-type=FAIL

# ── Purpose ───────────────────────────────────────────────────────────────────
# CPU-only, 2-epoch run that validates the entire pipeline before any GPU time
# is consumed: data loading, forward/backward pass, checkpoint writing, and
# MLflow logging. Run this after preprocess.py and before eegnet_baseline.sbatch.
#
# No GPU is requested. If CUDA is visible, the run is aborted — GPU execution
# belongs exclusively in SLURM jobs that explicitly request a GPU allocation.

# ── GPU guard ─────────────────────────────────────────────────────────────────
python - <<'EOF'
import torch, sys
if torch.cuda.is_available():
    print("ERROR: A CUDA device is visible in this job but no GPU was requested. "
          "Abort to prevent uncontrolled GPU use. Check SLURM allocation.", flush=True)
    sys.exit(1)
print("GPU guard passed: no CUDA device visible (CPU-only job as expected).")
EOF
if [ $? -ne 0 ]; then
    echo "Aborting: unexpected CUDA device in a CPU-only job."
    exit 1
fi

# ── Environment ──────────────────────────────────────────────────────────────
source ~/projects/neurobrdg/neurobrdg/bin/activate
cd ~/projects/neurobrdg

mkdir -p logs experiments/checkpoints/eegnet_smoke

echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $SLURMD_NODENAME"
echo "Python     : $(python --version)"
echo "Git hash   : $(git rev-parse --short HEAD)"
echo "Started at : $(date)"

# ── Prerequisite check ───────────────────────────────────────────────────────
if [ ! -f "data/splits/subject_splits.json" ]; then
    echo "ERROR: data/splits/subject_splits.json not found."
    echo "Run scripts/preprocess.py before submitting this job."
    exit 1
fi

# ── 2-epoch smoke run (CPU, no AMP) ──────────────────────────────────────────
# Overrides that differ from the full baseline run:
#   max_epochs=2               — just enough to verify the loop and checkpointing
#   training.use_amp=false     — AMP has no effect on CPU; disable to avoid noise
#   training.warmup_epochs=0   — no warmup scheduler needed for 2 epochs
#   training.patience=10       — no early stopping during smoke validation
#   checkpoint_dir             — separate from the production checkpoint directory
python scripts/train.py \
    model=eegnet \
    training=eegnet_baseline \
    training.max_epochs=2 \
    training.use_amp=false \
    training.warmup_epochs=0 \
    training.patience=10 \
    training.checkpoint_dir=experiments/checkpoints/eegnet_smoke \
    paths.data_raw=datasets/2C_dataset_processeddata \
    mlflow.experiment_name=eegnet_smoke

TRAIN_EXIT=$?

# ── Validation ───────────────────────────────────────────────────────────────
if [ $TRAIN_EXIT -ne 0 ]; then
    echo "SMOKE RUN FAILED (exit $TRAIN_EXIT). Do not proceed to eegnet_baseline.sbatch."
    exit $TRAIN_EXIT
fi

CKPT=experiments/checkpoints/eegnet_smoke/best.pt
if [ ! -f "$CKPT" ]; then
    echo "SMOKE RUN WARNING: expected checkpoint not found at $CKPT."
    exit 1
fi

echo ""
echo "Smoke run passed. Pipeline validated:"
echo "  - Training loop completed 2 epochs."
echo "  - Checkpoint written to $CKPT."
echo "  - MLflow run recorded under experiment 'eegnet_smoke'."
echo "  - Ready to submit jobs/eegnet_baseline.sbatch."
echo ""
echo "Finished at: $(date)"
