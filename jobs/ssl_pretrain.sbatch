#!/bin/bash
#SBATCH --job-name=nb_ssl_pretrain
#SBATCH --partition=msc
#SBATCH --gres=gpu:1g.10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/pretrain-%j.out
#SBATCH --error=logs/pretrain-%j.err
#SBATCH --mail-type=FAIL,END

# Submit from Windows with the current git hash injected:
#   [Windows] sbatch --export=GIT_COMMIT=$(git rev-parse HEAD) jobs/ssl_pretrain.sbatch

set -euo pipefail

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
    echo "Aborting: GPU check failed."
    exit 1
fi

mkdir -p logs experiments/checkpoints

echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $SLURMD_NODENAME"
echo "GPU        : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Python     : $(python --version)"
echo "Git hash   : ${GIT_COMMIT:-unknown}"
echo "Started at : $(date)"

# ── SSL pretraining ──────────────────────────────────────────────────────────
python scripts/pretrain.py \
    training=ssl_pretrain \
    mlflow.experiment_name=transformer_ssl_pretrain

echo "Finished at: $(date)"

# ── Post-run GPU summary ─────────────────────────────────────────────────────
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader
