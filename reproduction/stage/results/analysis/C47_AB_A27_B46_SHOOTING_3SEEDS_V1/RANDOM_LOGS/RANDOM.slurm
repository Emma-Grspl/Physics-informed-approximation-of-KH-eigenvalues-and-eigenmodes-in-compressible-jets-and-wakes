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

SCRIPT="$HOME/c47_ab_random_shooting_3seeds_v1.py"

printf '%s  %s\n' \
    "9909d76b39eb107f5b4fb2b5d21c60c4dff676f8fc8cdc748e67f278b03e05bf" \
    "$SCRIPT" | sha256sum -c -

python -u -B "$SCRIPT" \
    --mode chunk \
    --task "$SLURM_ARRAY_TASK_ID"

