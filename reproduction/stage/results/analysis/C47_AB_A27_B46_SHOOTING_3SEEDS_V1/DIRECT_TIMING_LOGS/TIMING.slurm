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

SCRIPT="$HOME/c47_ab_direct_timing_v1.py"

printf '%s  %s\n' \
    "26b462b900f0822b0ba3c3b91b491e94ba7969bade1ad00d5324fdc6adaec8ba" \
    "$SCRIPT" | sha256sum -c -

python -I -u -B "$SCRIPT" --mode run

