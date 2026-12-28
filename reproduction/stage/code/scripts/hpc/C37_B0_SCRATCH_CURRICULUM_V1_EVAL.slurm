#!/bin/bash
#SBATCH --job-name=C37_B0_EVAL
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00

set -euo pipefail

ARM="${1:?}"

module purge
module load pytorch-gpu/py3/2.1.1

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

unset PYTHONPATH

cd "$WORK/Part_III"

NAME="C37_B0_SCRATCH_CURRICULUM_V1"

OUT="results/learning/global_pinn/$NAME"
RES="results/analysis/$NAME"
LOG="results/analysis/${NAME}_LOGS"

sha256sum -c --quiet "$LOG/SOURCES.sha256"

python -u -B \
    code/scripts/learning/c37_b0_scratch_curriculum_v1.py \
    --mode eval \
    --arm "$ARM" \
    --train-dir "$OUT/$ARM" \
    --out "$RES/$ARM"

