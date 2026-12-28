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

SCRIPT="$HOME/c48_ab_harmonization_v1.py"

printf '%s  %s\n' \
    "f915c71e091125a6a12d394721c9a2a7de295db81d7724de2a81fe251308b638" \
    "$SCRIPT" | sha256sum -c -

echo "========== ANALYTICAL SELFTEST =========="

python -I -u -B "$SCRIPT" --mode selftest

echo "========== HARMONIZATION =========="

python -I -u -B "$SCRIPT" --mode run

