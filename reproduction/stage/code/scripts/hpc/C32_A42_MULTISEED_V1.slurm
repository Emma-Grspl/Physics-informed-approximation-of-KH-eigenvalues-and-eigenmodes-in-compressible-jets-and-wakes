#!/bin/bash
#SBATCH --job-name=C32_A42_SEED
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00

set -euo pipefail

SEED="${1:?Missing seed}"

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

NAME="C32_A42_MULTISEED_V1"

SCRIPT="code/scripts/learning/c32_a42_multiseed_v1.py"

OUT="results/learning/global_pinn/$NAME"

EVAL="results/analysis/$NAME"

LOG="results/analysis/${NAME}_LOGS"

sha256sum -c --quiet "$LOG/SOURCES.sha256"

echo "========== PARENT AND ANCHOR AUDIT =========="

python -u -B "$SCRIPT" \
    --mode preflight \
    --seed "$SEED"

echo "========== C32 REFINEMENT =========="

python -u -B "$SCRIPT" \
    --mode train \
    --seed "$SEED" \
    --out "$OUT/A_seed${SEED}"

echo "========== FROZEN CANDIDATE EVALUATION =========="

python -u -B "$SCRIPT" \
    --mode eval \
    --seed "$SEED" \
    --train-dir "$OUT/A_seed${SEED}" \
    --out "$EVAL/A_seed${SEED}"

echo "C32_A42_MULTISEED_COMPLETE $SEED"

