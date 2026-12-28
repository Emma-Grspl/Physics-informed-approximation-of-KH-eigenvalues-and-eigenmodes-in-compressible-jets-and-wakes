#!/bin/bash
#SBATCH --job-name=C31B41CAP
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --array=0-3

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

VARIANTS=(
    HEAD_LR2E5
    HEAD_LR1E4
    FULL_LR2E5
    FULL_LR1E4
)

VARIANT="${VARIANTS[$SLURM_ARRAY_TASK_ID]}"

sha256sum -c \
    results/analysis/C31_B41_SPECTRAL_CAPACITY_DIAGNOSTIC_V1/logs/SOURCES.sha256

exec python -B \
    code/scripts/analysis/c31_b41_spectral_capacity_diagnostic_v1.py \
    run --variant "$VARIANT"
