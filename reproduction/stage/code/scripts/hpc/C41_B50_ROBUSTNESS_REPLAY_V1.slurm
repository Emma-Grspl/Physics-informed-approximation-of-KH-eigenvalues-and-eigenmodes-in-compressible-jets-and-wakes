#!/bin/bash

set -euo pipefail

PHASE="${1:?}"
SEED="${2:?}"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

unset PYTHONPATH

if [[ "$PHASE" != "b0" ]]; then
    export CUDA_VISIBLE_DEVICES=""
fi

cd "$WORK/Part_III"

sha256sum -c --quiet \
    results/analysis/C41_B50_ROBUSTNESS_REPLAY_V1_LOGS/SOURCES.sha256

python -u -B \
    code/scripts/learning/c41_b50_robustness_replay_v1.py \
    --mode "$PHASE" \
    --seed "$SEED"

