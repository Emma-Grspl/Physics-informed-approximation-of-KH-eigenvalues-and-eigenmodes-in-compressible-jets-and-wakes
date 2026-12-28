#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${KIT:?}" "${OUT:?}" "${STAGE:?}" "${PYTHON:?}"
cd "$KIT"
sha256sum -c BUNDLE.sha256 >/dev/null
case "$1" in
worker) "$PYTHON" -u -B pilot.py worker --out "$OUT" --task "${SLURM_ARRAY_TASK_ID:?}";;
gate) "$PYTHON" -u -B pilot.py gate --out "$OUT";;
score) "$PYTHON" -u -B pilot.py score --out "$OUT" --stage "$STAGE";;
*) echo 'STOP: unknown mode'; exit 1;;
esac
