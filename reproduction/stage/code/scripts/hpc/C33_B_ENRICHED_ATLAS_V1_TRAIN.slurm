#!/bin/bash
#SBATCH --job-name=C33_B_TRAIN
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00

set -euo pipefail

ATLAS="${1:?}"

module purge
module load pytorch-gpu/py3/2.1.1

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

unset PYTHONPATH

cd "$WORK/Part_III"

NAME="C33_B_ENRICHED_ATLAS_V1"

OUT="results/learning/global_pinn/$NAME"

LOG="results/analysis/${NAME}_LOGS"

sha256sum -c --quiet "$LOG/SOURCES.sha256"

python -u -B \
    code/scripts/learning/c33_b_enriched_atlas_v1.py \
    --mode train \
    --atlas "$ATLAS" \
    --steps 800 \
    --out "$OUT/$ATLAS"

