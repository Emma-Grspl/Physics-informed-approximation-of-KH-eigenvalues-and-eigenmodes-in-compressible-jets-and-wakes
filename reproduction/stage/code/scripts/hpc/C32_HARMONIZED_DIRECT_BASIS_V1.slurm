#!/bin/bash
#SBATCH --job-name=C32_BASIS
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00

set -euo pipefail

MODE="${1:?}"
BRANCH="${2:?}"
DEST="${3:?}"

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

NAME="C32_HARMONIZED_DIRECT_BASIS_V1"

LOG="results/analysis/${NAME}_LOGS"

sha256sum -c --quiet "$LOG/SOURCES.sha256"

python -u -B \
    code/scripts/learning/c32_svd_direct_and_b0_basis_v1.py \
    --mode "$MODE" \
    --branch "$BRANCH" \
    --out "$DEST"

