#!/bin/bash
set -euo pipefail
: "${WORK:?WORK is not defined}"
export KIT
KIT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OUT="$WORK/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218"
export PYTHON
PYTHON=$(command -v python3)
STAGE="$WORK/Part_III_FINAL_STAGING_V1"
REFERENCE="$WORK/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL"
test ! -e "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

echo "========== KIT INTEGRITY =========="
(
    cd "$KIT"
    sha256sum -c BUNDLE.sha256
)
echo "========== PYTHON ENVIRONMENT =========="
"$PYTHON" -B - <<'PY'
import sys
import numpy
import scipy
import pandas
import torch
assert torch.__version__.split('+')[0] == '2.1.1', torch.__version__
assert numpy.__version__ == '1.24.4', numpy.__version__
assert scipy.__version__ == '1.11.4', scipy.__version__
print('ENVIRONMENT_PASS', sys.version.split()[0], torch.__version__, numpy.__version__, scipy.__version__, pandas.__version__)
PY

echo "========== SCORING SELFTEST =========="
"$PYTHON" -u -B "$KIT/predict.py" selftest

echo "========== PREPARE AND FREEZE =========="
"$PYTHON" -u -B "$KIT/predict.py" prepare \
    --stage "$STAGE" \
    --reference "$REFERENCE" \
    --out "$OUT"

echo "========== MODEL CANARY JOB =========="
JS=$(sbatch --parsable \
    --account=fdb@cpu --partition=cpu_p1 \
    --cpus-per-task=1 --time=00:20:00 \
    --job-name=P3_P2_MODEL_CHECK \
    --output="$OUT/logs/%x_%j.out" \
    --error="$OUT/logs/%x_%j.err" \
    "$KIT/job.sbatch" smoke)
JS="${JS%%;*}"
printf '%s\n' "$JS" > "$OUT/SMOKE_JOBID.txt"

echo "========== 9000 DIRECT PREDICTIONS =========="
JA=$(sbatch --parsable \
    --account=fdb@cpu --partition=cpu_p1 \
    --cpus-per-task=1 --time=02:00:00 \
    --array=0-8%3 --dependency="afterok:$JS" \
    --job-name=P3_P2_DIRECT \
    --output="$OUT/logs/%x_%A_%a.out" \
    --error="$OUT/logs/%x_%A_%a.err" \
    "$KIT/job.sbatch" worker)
JA="${JA%%;*}"
printf '%s\n' "$JA" > "$OUT/INFERENCE_JOBID.txt"

echo "========== SCORING AFTER OUTPUT FREEZE =========="
JR=$(sbatch --parsable \
    --account=fdb@cpu --partition=cpu_p1 \
    --cpus-per-task=1 --time=00:30:00 \
    --dependency="afterok:$JA" \
    --job-name=P3_P2_DIRECT_SCORE \
    --output="$OUT/logs/%x_%j.out" \
    --error="$OUT/logs/%x_%j.err" \
    "$KIT/job.sbatch" report)
JR="${JR%%;*}"
printf '%s\n' "$JR" > "$OUT/REPORT_JOBID.txt"
echo "SMOKE_JOB=$JS"
echo "INFERENCE_ARRAY=$JA"
echo "REPORT_JOB=$JR"
echo "OUT=$OUT"
echo "P2_DIRECT_PREDICTIONS_SUBMITTED"
squeue -j "$JS,$JA,$JR"
