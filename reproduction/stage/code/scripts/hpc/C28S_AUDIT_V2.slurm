#!/bin/bash
#SBATCH --job-name=C28S_AUDIT2
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --array=0-8%3
#SBATCH --output=results/logs/C28S_AUDIT_V2_%A_%a.out
#SBATCH --error=results/logs/C28S_AUDIT_V2_%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1

WEIGHTS=(0.01 0.05 0.20)
TAGS=(0010 0050 0200)
SEEDS=(12345 23456 34567)

I=$((SLURM_ARRAY_TASK_ID / 3))
J=$((SLURM_ARRAY_TASK_ID % 3))

WEIGHT="${WEIGHTS[$I]}"
TAG="${TAGS[$I]}"
SEED="${SEEDS[$J]}"

RUN="A_N030_seed${SEED}_steps10000_wrel${TAG}"

echo "C28-S AUDIT V2: $RUN"

python -m code.scripts.learning.c28s_spectral_audit_v2 \
  --seed "$SEED" \
  --relative-weight "$WEIGHT"

STATUS="results/learning/global_pinn/C28S_relative_v1_audit/$RUN/status.json"
test -s "$STATUS"

echo "C28-S AUDIT V2: PASS $RUN"
