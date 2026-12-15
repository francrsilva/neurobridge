#!/bin/bash
#SBATCH --job-name=nb_eegnet_baseline
#SBATCH --partition=msc
#SBATCH --gres=gpu:1g.10g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/eegnet_baseline-%j.out
#SBATCH --error=logs/eegnet_baseline-%j.err
#SBATCH --mail-type=FAIL,END

# ── GPU device capacity pre-flight ───────────────────────────────────────────
#
# Authorized allocation: one A100 1g.10g MIG instance.
# PyTorch reports total_memory for that slice as ~9537–9728 MiB depending on
# driver version (10 GB decimal = 9537 MiB; some drivers report 9728 MiB).
# Lower bound 8192 MiB rejects an unexpectedly small slice.
# Upper bound 10500 MiB rejects a 2g.20g (~19200 MiB) or larger allocation.
#
# NOTE: This check compares device capacity at job start. It cannot prevent an
# out-of-memory event that occurs within a single batch step during training.
# The Trainer's per-epoch safety check (neurobridge/training/memory.py) enforces
# the 8 GiB peak-reserved target and will abort the job if exceeded, but only
# at an epoch boundary — not instantaneously within a step.
python - <<'EOF'
import torch, sys
if not torch.cuda.is_available():
    print("ERROR: No CUDA device visible — was a GPU allocated?")
    sys.exit(1)
props = torch.cuda.get_device_properties(0)
total_mib = props.total_memory / 1024**2
LOW_MIB, HIGH_MIB = 8192, 10500
if total_mib < LOW_MIB:
    print(f"ERROR: GPU reports {total_mib:.0f} MiB total — below the expected "
          f"{LOW_MIB} MiB lower bound for a 1g.10g slice.", flush=True)
    sys.exit(1)
if total_mib > HIGH_MIB:
    print(f"ERROR: GPU reports {total_mib:.0f} MiB total — exceeds the "
          f"{HIGH_MIB} MiB upper bound for a 1g.10g slice. "
          f"A larger allocation has been provided; this job must not use it.", flush=True)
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

mkdir -p logs experiments/checkpoints

echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $SLURMD_NODENAME"
echo "GPU        : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Python     : $(python --version)"
echo "Git hash   : $(git rev-parse --short HEAD)"
echo "Started at : $(date)"

# ── Prerequisite check ───────────────────────────────────────────────────────
if [ ! -f "data/splits/subject_splits.json" ]; then
    echo "ERROR: data/splits/subject_splits.json not found."
    echo "Run scripts/preprocess.py before submitting this job."
    exit 1
fi

# ── EEGNet baseline training ─────────────────────────────────────────────────
# The Trainer's per-epoch safety check (gpu_safety_threshold_mib=8192) monitors
# peak reserved GPU memory after each epoch and aborts if the 8 GiB target is
# exceeded. See neurobridge/training/memory.py for the reservation-based check.
python scripts/train.py \
    model=eegnet \
    training=eegnet_baseline \
    paths.data_raw=datasets/2C_dataset_processeddata \
    mlflow.experiment_name=eegnet_baseline_2c

TRAIN_EXIT=$?

# ── Post-training GPU summary ─────────────────────────────────────────────────
echo "GPU memory summary at job end:"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

echo "Finished at: $(date)"
exit $TRAIN_EXIT
