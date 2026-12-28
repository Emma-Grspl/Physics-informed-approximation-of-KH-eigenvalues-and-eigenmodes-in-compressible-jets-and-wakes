#!/bin/bash
set -euo pipefail
: "${KIT:?}" "${OUT:?}" "${PREP:?}" "${PYTHON:?}"
(cd "$KIT"; sha256sum -c SHA256SUMS)
case "$1" in
pilot) exec "$PYTHON" -u -B "$KIT/train.py" --prep "$PREP" --out "$OUT" --task "$SLURM_ARRAY_TASK_ID" --pilot ;;
full) exec "$PYTHON" -u -B "$KIT/train.py" --prep "$PREP" --out "$OUT" --task "$SLURM_ARRAY_TASK_ID" ;;
report) exec "$PYTHON" -u -B "$KIT/evaluate.py" --out "$OUT" --work "$WORK" ;;
*) exit 2 ;;
esac
