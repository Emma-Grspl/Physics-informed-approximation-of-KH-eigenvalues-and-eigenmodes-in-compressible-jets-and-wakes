#!/bin/bash
set -euo pipefail
: "${WORK:?WORK non défini}"
export KIT
KIT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OUT="$WORK/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220"
export PYTHON
PYTHON=$(command -v python3)
test ! -e "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

echo "========== KIT INTEGRITY =========="
(
    cd "$KIT"
    sha256sum -c BUNDLE.sha256
)
"$PYTHON" -B - <<'PY'
import sys,numpy,scipy,torch
assert numpy.__version__=='1.24.4',numpy.__version__
assert scipy.__version__=='1.11.4',scipy.__version__
assert torch.__version__.split('+')[0]=='2.1.1',torch.__version__
print('P3_ENVIRONMENT_PASS',sys.version.split()[0],numpy.__version__,scipy.__version__,torch.__version__)
PY

echo "========== PURE SELFTEST =========="
"$PYTHON" -u -B "$KIT/bench.py" selftest

echo "========== PREPARE AND FREEZE =========="
"$PYTHON" -u -B "$KIT/bench.py" prepare --work "$WORK" --out "$OUT"
read -r PILOT_LAST FULL_FIRST FULL_LAST < <(
    "$PYTHON" -B - "$OUT/PLAN.json" <<'PY'
import sys,json
p=json.load(open(sys.argv[1]))
print(p['pilot_tasks'][-1],*p['full_task_range'])
PY
)

JS=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 \
    --time=00:30:00 --job-name=P3_CPU_MODEL_CHECK \
    --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" \
    "$KIT/job.sbatch" smoke)
JS="${JS%%;*}"; printf '%s\n' "$JS" > "$OUT/SMOKE_JOBID.txt"

JD=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 \
    --time=03:00:00 --array=0-8%3 --dependency="afterok:$JS" \
    --job-name=P3_CPU_DIRECT \
    --output="$OUT/logs/%x_%A_%a.out" --error="$OUT/logs/%x_%A_%a.err" \
    "$KIT/job.sbatch" direct)
JD="${JD%%;*}"; printf '%s\n' "$JD" > "$OUT/DIRECT_JOBID.txt"

JI=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 \
    --time=00:30:00 --array=0-17%4 --dependency="afterok:$JS" \
    --job-name=P3_CPU_INIT \
    --output="$OUT/logs/%x_%A_%a.out" --error="$OUT/logs/%x_%A_%a.err" \
    "$KIT/job.sbatch" init)
JI="${JI%%;*}"; printf '%s\n' "$JI" > "$OUT/INIT_JOBID.txt"

JP=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 \
    --time=04:00:00 --array="0-${PILOT_LAST}%4" --dependency="afterok:$JS" \
    --job-name=P3_CPU_SHOOT_PILOT \
    --output="$OUT/logs/%x_%A_%a.out" --error="$OUT/logs/%x_%A_%a.err" \
    "$KIT/job.sbatch" shooting)
JP="${JP%%;*}"; printf '%s\n' "$JP" > "$OUT/PILOT_JOBID.txt"

JG=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 \
    --time=00:20:00 --dependency="afterok:$JP" --job-name=P3_CPU_GATE \
    --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" \
    "$KIT/job.sbatch" pilot-check)
JG="${JG%%;*}"; printf '%s\n' "$JG" > "$OUT/GATE_JOBID.txt"

JF=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 \
    --time=04:00:00 --array="${FULL_FIRST}-${FULL_LAST}%16" \
    --dependency="afterok:$JG" --job-name=P3_CPU_SHOOT_FULL \
    --output="$OUT/logs/%x_%A_%a.out" --error="$OUT/logs/%x_%A_%a.err" \
    "$KIT/job.sbatch" shooting)
JF="${JF%%;*}"; printf '%s\n' "$JF" > "$OUT/FULL_JOBID.txt"

JR=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 \
    --time=01:00:00 --dependency="afterok:$JD:$JI:$JF" --job-name=P3_CPU_REPORT \
    --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" \
    "$KIT/job.sbatch" report)
JR="${JR%%;*}"; printf '%s\n' "$JR" > "$OUT/REPORT_JOBID.txt"

echo "SMOKE_JOB=$JS"
echo "DIRECT_ARRAY=$JD"
echo "INITIALIZATION_ARRAY=$JI"
echo "SHOOTING_PILOT=$JP"
echo "PILOT_GATE=$JG"
echo "SHOOTING_FULL=$JF"
echo "REPORT_JOB=$JR"
echo "OUT=$OUT"
echo "P3_CPU_BENCHMARK_SUBMITTED"
squeue -j "$JS,$JD,$JI,$JP,$JG,$JF,$JR"
