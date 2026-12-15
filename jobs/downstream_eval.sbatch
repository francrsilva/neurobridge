#!/bin/bash
#SBATCH --job-name=nb_downstream
#SBATCH --partition=msc
#SBATCH --gres=gpu:1g.10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/downstream-%j.out
#SBATCH --error=logs/downstream-%j.err
#SBATCH --mail-type=FAIL,END

# Submit from Windows with mode and git hash:
#   [Windows] sbatch --export=GIT_COMMIT=$(git rev-parse HEAD),DOWNSTREAM_MODE=scratch jobs/downstream_eval.sbatch
#   [Windows] sbatch --export=GIT_COMMIT=$(git rev-parse HEAD),DOWNSTREAM_MODE=linear_probe jobs/downstream_eval.sbatch
#   [Windows] sbatch --export=GIT_COMMIT=$(git rev-parse HEAD),DOWNSTREAM_MODE=fine_tune jobs/downstream_eval.sbatch

set -euo pipefail

DOWNSTREAM_MODE="${DOWNSTREAM_MODE:-scratch}"

# ── Environment ──────────────────────────────────────────────────────────────
source ~/projects/neurobrdg/neurobrdg/bin/activate
cd ~/projects/neurobrdg

# ── Safety check: require A100 1g.10g (8 192–10 500 MiB) ────────────────────
if python - <<'EOF'
import torch, sys
if not torch.cuda.is_available():
    print("ERROR: No CUDA device visible.", flush=True)
    sys.exit(1)
props = torch.cuda.get_device_properties(0)
total_mib = props.total_memory / 1024**2
if total_mib < 8192 or total_mib > 10500:
    print(f"ERROR: GPU has {total_mib:.0f} MiB — expected 1g.10g MIG (8 192–10 500 MiB).", flush=True)
    sys.exit(1)
sys.exit(0)
EOF
then
    echo "GPU safety check passed."
else
    echo "Aborting: GPU allocation is outside the expected 1g.10g MIG range."
    exit 1
fi

mkdir -p logs experiments/checkpoints

echo "Job ID          : $SLURM_JOB_ID"
echo "Node            : $SLURMD_NODENAME"
echo "GPU             : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Python          : $(python --version)"
echo "Git hash        : ${GIT_COMMIT:-unknown}"
echo "Downstream mode : $DOWNSTREAM_MODE"
echo "Started at      : $(date)"

# ── Select training config by mode ───────────────────────────────────────────
case "$DOWNSTREAM_MODE" in
    scratch)
        TRAINING_CFG="downstream_scratch"
        EXPERIMENT="transformer_scratch"
        ;;
    linear_probe)
        TRAINING_CFG="downstream_probe"
        EXPERIMENT="transformer_linear_probe"
        ;;
    fine_tune)
        TRAINING_CFG="downstream_finetune"
        EXPERIMENT="transformer_finetune"
        ;;
    *)
        echo "ERROR: Unknown DOWNSTREAM_MODE '$DOWNSTREAM_MODE'."
        exit 1
        ;;
esac

python scripts/downstream.py \
    training="${TRAINING_CFG}" \
    mlflow.experiment_name="${EXPERIMENT}"

echo "Finished at: $(date)"

# ── Post-run GPU summary ─────────────────────────────────────────────────────
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader
