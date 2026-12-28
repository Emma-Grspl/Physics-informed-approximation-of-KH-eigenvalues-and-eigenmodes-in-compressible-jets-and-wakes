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

SCRIPT="$HOME/c47_ab_pinn_shooting_3seeds_v1.py"
RANDOM_SCRIPT="$HOME/c47_ab_random_shooting_3seeds_v1.py"

printf '%s  %s\n' \
    "005485d3145443977c99b54096e362fbe1d188ded61875a95beab074af3f58c1" \
    "$SCRIPT" | sha256sum -c -

printf '%s  %s\n' \
    "9909d76b39eb107f5b4fb2b5d21c60c4dff676f8fc8cdc748e67f278b03e05bf" \
    "$RANDOM_SCRIPT" | sha256sum -c -

python -I -u -B "$SCRIPT" \
    --mode chunk \
    --task "$SLURM_ARRAY_TASK_ID"

