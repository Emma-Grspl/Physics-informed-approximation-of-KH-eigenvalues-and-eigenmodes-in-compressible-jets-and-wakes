#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${KIT:?}" "${OUT:?}" "${PYTHON:?}" "${WORK:?}"
(cd "$KIT"; sha256sum -c SHA256SUMS)
exec "$PYTHON" -u -B "$KIT/p10.py" --work "$WORK" --out "$OUT"
