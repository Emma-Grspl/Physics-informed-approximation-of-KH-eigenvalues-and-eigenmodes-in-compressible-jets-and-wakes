#!/bin/bash
#SBATCH --job-name=C34_B_CLASSICAL_V2
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --array=1-8%4
#SBATCH --time=02:00:00

set -euo pipefail

MANIFEST_SHA="${1:?Missing candidate manifest SHA}"

module purge
module load pytorch-gpu/py3/2.1.1

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

unset PYTHONPATH

cd "$WORK/Part_III"

OUT="results/classical/C34_B_CLASSICAL_8_NEW_ANCHORS_V2"

sha256sum -c --quiet "$OUT/logs/SOURCES.sha256"

python -u -B \
    code/scripts/classical/c34_b_classical_anchors_v2.py \
    --mode solve \
    --manifest-sha "$MANIFEST_SHA" \
    --candidate-id "$SLURM_ARRAY_TASK_ID"

