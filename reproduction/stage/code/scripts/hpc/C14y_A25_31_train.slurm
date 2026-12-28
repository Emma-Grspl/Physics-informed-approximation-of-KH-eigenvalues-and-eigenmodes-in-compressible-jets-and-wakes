#!/bin/bash
#SBATCH --job-name=C14Y_ATRAIN
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-20
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C14Y_ATRAIN_%A_%a.out
#SBATCH --error=results/logs/C14Y_ATRAIN_%A_%a.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}"

BUDGETS=(
    25
    26
    27
    28
    29
    30
    31
)

SEEDS=(
    12345
    23456
    34567
)

TASK_ID="$SLURM_ARRAY_TASK_ID"

BUDGET_INDEX=$(( TASK_ID / 3 ))
SEED_INDEX=$(( TASK_ID % 3 ))

BUDGET="${BUDGETS[$BUDGET_INDEX]}"

SEED="${SEEDS[$SEED_INDEX]}"

echo "============================================================"
echo "C14y TRAIN"
echo "task   = $TASK_ID"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
  code/scripts/learning/c14h_train_A_corefactor.py \
  --branch A \
  --budget "$BUDGET" \
  --steps 10000 \
  --seed "$SEED" \
  --core-scale 1.0
