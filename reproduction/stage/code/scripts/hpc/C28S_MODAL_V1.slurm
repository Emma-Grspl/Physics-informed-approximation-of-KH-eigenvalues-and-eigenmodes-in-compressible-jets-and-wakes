#!/bin/bash
#SBATCH --job-name=C28S_MODAL
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:45:00
#SBATCH --array=0-5%3
#SBATCH --output=results/logs/C28S_MODAL_%A_%a.out
#SBATCH --error=results/logs/C28S_MODAL_%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1

TAGS=(0050 0200)
SEEDS=(12345 23456 34567)

I=$((SLURM_ARRAY_TASK_ID / 3))
J=$((SLURM_ARRAY_TASK_ID % 3))

TAG="${TAGS[$I]}"
SEED="${SEEDS[$J]}"

RUN="A_N030_seed${SEED}_steps10000"

echo "C28-S MODAL: tag=$TAG seed=$SEED"

python -m \
  "code.scripts.learning.c28s_full_modal_audit_wrel${TAG}_v1" \
  --branch A \
  --budget 30 \
  --seed "$SEED" \
  --steps 10000

STATUS="results/learning/global_pinn/C28S_WREL${TAG}_MODAL_V1/$RUN/status.json"

test -s "$STATUS"

echo "C28-S MODAL: PASS tag=$TAG seed=$SEED"
