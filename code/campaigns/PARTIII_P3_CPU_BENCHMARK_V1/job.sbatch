#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${KIT:?}" "${OUT:?}" "${PYTHON:?}"
case "${1:-}" in
    smoke|pilot-check|report)
        exec "$PYTHON" -u -B "$KIT/bench.py" "$1" --out "$OUT" ;;
    direct|init|shooting)
        exec "$PYTHON" -u -B "$KIT/bench.py" "$1" --out "$OUT" --task "${SLURM_ARRAY_TASK_ID:?}" ;;
    *) exit 1 ;;
esac
