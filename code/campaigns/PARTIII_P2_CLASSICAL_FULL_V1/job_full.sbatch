#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "$1" in
worker) exec "$PYTHON" -u -B "$KIT/full.py" worker --out "$OUT" --task "$(( $2 + SLURM_ARRAY_TASK_ID ))";;
report) exec "$PYTHON" -u -B "$KIT/full.py" report --out "$OUT";;
*) exit 1;;
esac
