#!/bin/bash
#SBATCH --job-name=C29W_AUDIT
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --array=0-5%3
#SBATCH --output=results/logs/C29W_AUDIT_%A_%a.out
#SBATCH --error=results/logs/C29W_AUDIT_%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1

WEIGHTS=(1.0 2.0)
TAGS=(1000 2000)
SEEDS=(12345 23456 34567)

I=$((SLURM_ARRAY_TASK_ID / 3))
J=$((SLURM_ARRAY_TASK_ID % 3))

WM="${WEIGHTS[$I]}"
TAG="${TAGS[$I]}"
SEED="${SEEDS[$J]}"

BASE="A_N030_seed${SEED}_steps10000"
RUN="${BASE}_wrel0200_wmode${TAG}"

python -m code.scripts.learning.c29w_spectral_audit_v1 \
  --seed "$SEED" \
  --relative-weight 0.20 \
  --modal-weight "$WM"

test -s "results/learning/global_pinn/C29W_modalweight_v1_spectral_audit/$RUN/status.json"

python -m \
  "code.scripts.learning.c29w_full_modal_audit_wmode${TAG}_v1" \
  --branch A --budget 30 \
  --seed "$SEED" --steps 10000

test -s "results/learning/global_pinn/C29W_WMODE${TAG}_MODAL_V1/$BASE/status.json"

echo "C29-W AUDIT: PASS weight=$WM seed=$SEED"
