#!/bin/bash
#SBATCH --job-name=C29W_MAIN
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --array=0-5%3
#SBATCH --output=results/logs/C29W_MAIN_%A_%a.out
#SBATCH --error=results/logs/C29W_MAIN_%A_%a.err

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

python -m code.scripts.learning.c29w_train_modal_weight_v1 \
  --branch A --budget 30 --core-scale 1.0 \
  --relative-weight 0.20 --modal-weight "$WM" \
  --seed "$SEED" --steps 10000

RUN="A_N030_seed${SEED}_steps10000_wrel0200_wmode${TAG}"
test -s "results/learning/global_pinn/C29W_modalweight_v1_train/$RUN/checkpoint.pt"

echo "C29-W MAIN: PASS weight=$WM seed=$SEED"
