#!/bin/bash

set -euo pipefail

SEED="${1:?}"

module purge
module load pytorch-gpu/py3/2.1.1

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

unset PYTHONPATH

cd "$WORK/Part_III"

sha256sum -c --quiet \
    results/analysis/C41_B50_LOCAL_CI_COMMON_3SEEDS_V1_LOGS/SOURCES.sha256

SCRIPT="code/scripts/learning/c41_local_ci_robustness_v1.py"

echo "========== OVERLAP CI TRAIN =========="

python -u -B "$SCRIPT" \
    --seed "$SEED" \
    --mode train

echo "========== OVERLAP CI EVAL =========="

python -u -B "$SCRIPT" \
    --seed "$SEED" \
    --mode eval

echo "========== LOCAL CI =========="

python -u -B "$SCRIPT" \
    --seed "$SEED" \
    --mode local

echo "COMMON_PROTOCOL_COMPLETE $SEED"

