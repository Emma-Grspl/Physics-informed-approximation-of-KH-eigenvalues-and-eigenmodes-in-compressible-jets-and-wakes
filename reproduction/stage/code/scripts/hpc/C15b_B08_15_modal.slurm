#!/bin/bash
#SBATCH --job-name=C15B_BMODAL
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-23
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C15B_BMODAL_%A_%a.out
#SBATCH --error=results/logs/C15B_BMODAL_%A_%a.err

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
    8
    9
    10
    11
    12
    13
    14
    15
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
echo "C15b — BRANCH B MODAL AUDIT"
echo "task   = $TASK_ID"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
  code/scripts/learning/c15b_audit_B_fine_budget.py \
  --branch B \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --steps 10000
