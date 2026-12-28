#!/bin/bash
#SBATCH --job-name=C27A_MODAL
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --array=0-2%3
#SBATCH --output=results/logs/C27A_MODAL_%A_%a.out
#SBATCH --error=results/logs/C27A_MODAL_%A_%a.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1

SEEDS=(12345 23456 34567)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

RUN="A_N030_seed${SEED}_steps10000"

CKPT="results/learning/global_pinn/C27A_spectral_v1_train/$RUN/checkpoint.pt"

test -s "$CKPT"

echo "=========================================="
echo "C27A COMPLETE MODAL AUDIT"
echo "Seed: $SEED"
echo "Checkpoint: $CKPT"
echo "=========================================="

python -m code.scripts.learning.c27a_full_modal_audit_v1 \
  --branch A \
  --budget 30 \
  --seed "$SEED" \
  --steps 10000

STATUS="results/learning/global_pinn/C27A_spectral_v1_modal_audit/$RUN/status.json"

test -s "$STATUS"

echo "C27A MODAL AUDIT: PASS seed=$SEED"
