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

RUN="$PWD/results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1"

sha256sum -c \
    "$RUN/C49_CONTINUATION_REPAIR_LOGS_V2/SOURCES.sha256"

python -I -u -B \
    "$HOME/c49_continuation_repair_v2.py" \
    --mode chunk \
    --task "$SLURM_ARRAY_TASK_ID"

