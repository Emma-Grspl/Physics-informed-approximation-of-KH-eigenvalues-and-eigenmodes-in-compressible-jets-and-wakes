#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
case "$1" in
    smoke) exec "$PYTHON" -u -B "$KIT/predict.py" smoke --out "$OUT" ;;
    worker) exec "$PYTHON" -u -B "$KIT/predict.py" worker --out "$OUT" --task "${SLURM_ARRAY_TASK_ID:?}" ;;
    report) exec "$PYTHON" -u -B "$KIT/predict.py" report --out "$OUT" ;;
    *) exit 1 ;;
esac
