#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${KIT:?}" "${OUT:?}" "${RECOVERY:?}" "${PYTHON:?}"
cd "$RECOVERY"
sha256sum -c SHA256SUMS
case "${1:-}" in
    retry-report)
        "$PYTHON" -u -B "$RECOVERY/recover.py" retry
        "$PYTHON" -u -B "$RECOVERY/recover.py" report
        ;;
    report)
        "$PYTHON" -u -B "$RECOVERY/recover.py" report
        ;;
    *) echo "STOP: invalid mode" >&2; exit 1 ;;
esac
