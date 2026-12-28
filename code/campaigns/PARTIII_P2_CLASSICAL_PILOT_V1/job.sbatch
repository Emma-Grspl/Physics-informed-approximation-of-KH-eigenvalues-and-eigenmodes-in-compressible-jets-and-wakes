#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "$1" in
worker) exec "$PYTHON" -u -B "$KIT/p2.py" worker --out "$OUT" --task "$SLURM_ARRAY_TASK_ID";;
report) exec "$PYTHON" -u -B "$KIT/p2.py" report --out "$OUT";;
*) echo 'invalid mode' >&2; exit 1;;
esac
