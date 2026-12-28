#!/bin/bash
#SBATCH --job-name=C31_HARM_FIX1
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

cd "$WORK/Part_III"

NAME="C31_AB_HARMONIZED_METRICS_FIX1"

LOG="results/analysis/${NAME}_LOGS"

sha256sum -c --quiet "$LOG/SOURCES.sha256"

python -u -B \
    code/scripts/analysis/c31_harmonized_metrics_fix1.py

