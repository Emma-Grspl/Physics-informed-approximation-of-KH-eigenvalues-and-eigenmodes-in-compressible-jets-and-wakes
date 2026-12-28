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

export PYTHONPATH="$PWD:$PWD/code/src"

SCRIPT="$HOME/c48_ab_random_loguniform_v1.py"

printf '%s  %s\n' \
    "33f70e8092f75798d76b58d66f716139934ce8b218eb1194ae3efc463973aeee" \
    "$SCRIPT" | sha256sum -c -

python -u -B "$SCRIPT" \
    --mode chunk \
    --task "$SLURM_ARRAY_TASK_ID"

