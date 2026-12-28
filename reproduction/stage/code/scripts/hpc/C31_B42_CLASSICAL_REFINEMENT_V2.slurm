#!/bin/bash
#SBATCH --job-name=B42_REFINE_V2
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --array=4-7%4
#SBATCH --output=results/classical/C31_B42_CLASSICAL_REFINEMENT_V2/logs/%x_%A_%a.out
#SBATCH --error=results/classical/C31_B42_CLASSICAL_REFINEMENT_V2/logs/%x_%A_%a.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

OLD="results/classical/C31_B42_CLASSICAL_8_NEW_ANCHORS_V1"

RUN="results/classical/C31_B42_CLASSICAL_REFINEMENT_V2"

sha256sum -c "$OLD/logs/SOURCES.sha256"

sha256sum -c "$RUN/logs/SOURCES.sha256"

python -B \
    code/scripts/classical/c31_b42_classical_refinement_v2.py \
    --candidate-id "$SLURM_ARRAY_TASK_ID"

