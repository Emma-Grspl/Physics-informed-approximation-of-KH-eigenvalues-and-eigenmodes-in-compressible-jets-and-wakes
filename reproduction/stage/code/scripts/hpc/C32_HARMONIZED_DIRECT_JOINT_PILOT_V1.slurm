#!/bin/bash
#SBATCH --job-name=C32_JOINT_PILOT
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00

set -euo pipefail

BRANCH="${1:?}"
SEED="${2:?}"

module purge
module load pytorch-gpu/py3/2.1.1

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

unset PYTHONPATH

cd "$WORK/Part_III"

NAME="C32_HARMONIZED_DIRECT_JOINT_PILOT_V1"

OUT="results/learning/global_pinn/$NAME"

LOG="results/analysis/${NAME}_LOGS"

sha256sum -c --quiet "$LOG/SOURCES.sha256"

python -u -B \
    code/scripts/learning/c32_joint_anchor_pilot_v1.py \
    --audit-script \
        code/scripts/analysis/c32_anchor_audit_v1.py \
    --pilot-script \
        code/scripts/learning/c32_head_capacity_pilot_v1.py \
    --branch "$BRANCH" \
    --seed "$SEED" \
    --adam-steps 300 \
    --blocks 8 \
    --out "$OUT/${BRANCH}_seed${SEED}"

