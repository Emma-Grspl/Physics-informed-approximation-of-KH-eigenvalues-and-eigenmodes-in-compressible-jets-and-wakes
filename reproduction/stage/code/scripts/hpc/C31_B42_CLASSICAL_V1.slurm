#!/bin/bash
#SBATCH --job-name=B42_CLASSICAL
#SBATCH --account=fdb@cpu
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --array=1-8%4
#SBATCH --output=results/classical/C31_B42_CLASSICAL_8_NEW_ANCHORS_V1/logs/%x_%A_%a.out
#SBATCH --error=results/classical/C31_B42_CLASSICAL_8_NEW_ANCHORS_V1/logs/%x_%A_%a.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

RUN="results/classical/C31_B42_CLASSICAL_8_NEW_ANCHORS_V1"

sha256sum -c "$RUN/logs/SOURCES.sha256"

python -B \
    code/scripts/classical/c31_b42_classical_anchors_v1.py \
    --candidate-id "$SLURM_ARRAY_TASK_ID"

