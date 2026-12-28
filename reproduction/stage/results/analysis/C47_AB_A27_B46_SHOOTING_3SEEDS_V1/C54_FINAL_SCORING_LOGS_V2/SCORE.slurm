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

RUN="$PWD/results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1"

REPLAY="$RUN/C54_A27_DIRECT_REPLAY_V1"
OUT="$RUN/C54_FINAL_SCORING_V2"

SCRIPT="$HOME/c54_final_scoring_v2.py"

sha256sum -c \
    "$RUN/C54_FINAL_SCORING_LOGS_V2/SOURCES.sha256"

echo "========== A27 FROZEN DIRECT REPLAY =========="

if [[ ! -e "$REPLAY" ]]; then

    python -u -B "$SCRIPT" --mode replay-a

fi

test -f "$REPLAY/MANIFEST.json"

echo "========== FINAL SCORING =========="

python -u -B "$SCRIPT" --mode run

test -f "$OUT/MANIFEST.json"

echo "C54_PIPELINE_COMPLETE"
echo "NO_TRAINING"
echo "NO_ROOT_SEARCH"
echo "NO_DELETION"

