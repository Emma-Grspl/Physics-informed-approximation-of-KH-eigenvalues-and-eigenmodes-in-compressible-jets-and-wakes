#!/bin/bash
set -euo pipefail
: "${WORK:?WORK is not defined}"
export KIT
KIT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OUT="$WORK/PARTIII_P2_SHOOTING_RUN_V1_20261219"
export PYTHON
PYTHON=$(command -v python3)
DIRECT="$WORK/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218"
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
import sys, numpy, scipy, pandas
assert numpy.__version__ == '1.24.4', numpy.__version__
assert scipy.__version__ == '1.11.4', scipy.__version__
print('ENVIRONMENT_PASS', sys.version.split()[0], numpy.__version__, scipy.__version__, pandas.__version__)
PY

echo "========== NUMERICAL AND SCORING SELFTEST =========="
"$PYTHON" -u -B "$KIT/shoot.py" selftest

echo "========== INITIALIZATION FREEZE =========="
"$PYTHON" -u -B "$KIT/shoot.py" prepare \
    --direct "$DIRECT" --stage "$STAGE" \
    --reference "$REFERENCE" --out "$OUT"
read -r PILOT_LAST FULL_FIRST FULL_LAST < <(
    "$PYTHON" -B - "$OUT/PLAN.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
print(p['pilot_tasks'][-1],*p['full_task_range'])
PY
)

echo "========== PILOT =========="
JP=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 \
    --cpus-per-task=1 --time=04:00:00 \
    --array="0-${PILOT_LAST}%2" \
    --job-name=P3_P2_SHOOT_PILOT \
    --output="$OUT/logs/%x_%A_%a.out" \
    --error="$OUT/logs/%x_%A_%a.err" \
    "$KIT/job.sbatch" worker)
JP="${JP%%;*}"
printf '%s\n' "$JP" > "$OUT/PILOT_JOBID.txt"

JG=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 \
    --cpus-per-task=1 --time=00:20:00 \
    --dependency="afterok:$JP" \
    --job-name=P3_P2_SHOOT_GATE \
    --output="$OUT/logs/%x_%j.out" \
    --error="$OUT/logs/%x_%j.err" \
    "$KIT/job.sbatch" pilot-check)
JG="${JG%%;*}"
printf '%s\n' "$JG" > "$OUT/GATE_JOBID.txt"

echo "========== FULL CAMPAIGN =========="
JF=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 \
    --cpus-per-task=1 --time=04:00:00 \
    --array="${FULL_FIRST}-${FULL_LAST}%16" \
    --dependency="afterok:$JG" \
    --job-name=P3_P2_SHOOT_FULL \
    --output="$OUT/logs/%x_%A_%a.out" \
    --error="$OUT/logs/%x_%A_%a.err" \
    "$KIT/job.sbatch" worker)
JF="${JF%%;*}"
printf '%s\n' "$JF" > "$OUT/FULL_JOBID.txt"

echo "========== FINAL REPORT =========="
JR=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 \
    --cpus-per-task=1 --time=02:00:00 \
    --dependency="afterok:$JF" \
    --job-name=P3_P2_SHOOT_SCORE \
    --output="$OUT/logs/%x_%j.out" \
    --error="$OUT/logs/%x_%j.err" \
    "$KIT/job.sbatch" report)
JR="${JR%%;*}"
printf '%s\n' "$JR" > "$OUT/REPORT_JOBID.txt"
echo "PILOT_ARRAY=$JP"
echo "PILOT_GATE=$JG"
echo "FULL_ARRAY=$JF"
echo "REPORT_JOB=$JR"
echo "OUT=$OUT"
echo "P2_SHOOTING_SUBMITTED"
squeue -j "$JP,$JG,$JF,$JR"
