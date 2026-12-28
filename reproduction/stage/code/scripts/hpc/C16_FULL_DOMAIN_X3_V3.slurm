#!/bin/bash
#SBATCH --job-name=C16_FULL_V3
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-5
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C16_FULL_V3_%A_%a.out
#SBATCH --error=results/logs/C16_FULL_V3_%A_%a.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

export PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SEEDS=(
    12345
    23456
    34567
)

TASK="$SLURM_ARRAY_TASK_ID"

if [ "$TASK" -lt 3 ]; then

    BRANCH=A
    BUDGET=30
    SEED="${SEEDS[$TASK]}"

else

    BRANCH=B
    BUDGET=9
    IDX=$(( TASK - 3 ))
    SEED="${SEEDS[$IDX]}"

fi

echo "============================================================"
echo "C16 FINAL FULL-DOMAIN ×3 — V3"
echo "task   = $TASK"
echo "branch = $BRANCH"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
    code/scripts/learning/c16_full_domain_audit_v3.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000
