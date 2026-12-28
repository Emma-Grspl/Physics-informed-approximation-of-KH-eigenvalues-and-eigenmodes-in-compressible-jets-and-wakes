#!/bin/bash
#SBATCH --job-name=C38_B0_DIAG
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

NAME="C38_B0_REJECTED_SCRATCH_DIAGNOSTIC_V1"

sha256sum -c --quiet \
    "results/analysis/${NAME}_LOGS/SOURCES.sha256"

python -u -B \
    code/scripts/analysis/c38_b0_rejected_scratch_diagnostic_v1.py \
    --arm "$ARM" \
    --train-dir "results/learning/global_pinn/C37_B0_SCRATCH_CURRICULUM_V1/$ARM" \
    --out "results/analysis/$NAME/$ARM"

