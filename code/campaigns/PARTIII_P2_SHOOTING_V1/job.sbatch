#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${KIT:?}" "${OUT:?}" "${PYTHON:?}"
case "${1:-}" in
    worker) exec "$PYTHON" -u -B "$KIT/shoot.py" worker --out "$OUT" --task "${SLURM_ARRAY_TASK_ID:?}" ;;
    pilot-check) exec "$PYTHON" -u -B "$KIT/shoot.py" pilot-check --out "$OUT" ;;
    report) exec "$PYTHON" -u -B "$KIT/shoot.py" report --out "$OUT" ;;
    *) echo "Unknown job mode" >&2; exit 1 ;;
esac
