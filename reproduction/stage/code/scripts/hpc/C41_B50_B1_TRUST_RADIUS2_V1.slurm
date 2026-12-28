#!/bin/bash

set -euo pipefail

PHASE="${1:?}"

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
    results/analysis/C41_B50_B1_TRUST_RADIUS2_V1_LOGS/SOURCES.sha256

python -u -B \
    code/scripts/learning/c41_b1_trust_radius2_v1.py \
    --mode "$PHASE"

