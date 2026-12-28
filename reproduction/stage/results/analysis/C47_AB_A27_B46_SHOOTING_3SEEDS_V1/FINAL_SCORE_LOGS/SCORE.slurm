#!/bin/bash

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

unset PYTHONPATH

SCRIPT="$HOME/c47_ab_final_score_v1.py"

printf '%s  %s\n' \
    "628efc13dea2a4cc64ab5332f407a3b7b5ad3a2ad7e4e5be9a9bbebd587b725a" \
    "$SCRIPT" | sha256sum -c -

python -I -u -B "$SCRIPT" --mode score

echo "NO_NEW_SHOOTING"
echo "NO_TRAINING"
echo "NO_DELETION"

