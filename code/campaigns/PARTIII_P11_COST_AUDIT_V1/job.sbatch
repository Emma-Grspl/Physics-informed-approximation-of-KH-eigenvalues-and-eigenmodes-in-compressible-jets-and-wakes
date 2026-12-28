#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${KIT:?}" "${OUT:?}" "${WORK:?}" "${PYTHON:?}"
(cd "$KIT"; sha256sum -c SHA256SUMS)
exec "$PYTHON" -u -B "$KIT/cost.py" --work "$WORK" --out "$OUT/FINAL" --store "$STORE"
