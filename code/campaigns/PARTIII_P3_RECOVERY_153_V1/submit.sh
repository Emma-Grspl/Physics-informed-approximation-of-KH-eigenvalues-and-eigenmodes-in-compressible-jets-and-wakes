#!/bin/bash
set -euo pipefail
: "${WORK:?}"
export KIT="$WORK/PARTIII_P3_CPU_BENCHMARK_V1"
export OUT="$WORK/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220"
export RECOVERY
RECOVERY=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHON
PYTHON=$(command -v python3)
(
 cd "$RECOVERY"
 sha256sum -c SHA256SUMS
)
test ! -e "$OUT/shooting/0153"
test ! -e "$OUT/FINAL"
test ! -e "$OUT/TASK153_RETRY_JOBID.txt"
OLD=$(cat "$OUT/REPORT_JOBID.txt")
STATE=$(sacct -X -n -P -j "$OLD" --format=State | awk -F'|' 'NF {print $1;exit}')
test "$STATE" = PENDING
JP=$(sbatch --parsable --export=ALL \
 --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 \
 --time=04:00:00 --job-name=P3_CPU_RETRY153 \
 --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" \
 "$RECOVERY/job.sbatch" retry)
JP="${JP%%;*}"
printf '%s\n' "$JP" > "$OUT/TASK153_RETRY_JOBID.txt"
JD=$(cat "$OUT/DIRECT_JOBID.txt")
JI=$(cat "$OUT/INIT_JOBID.txt")
JR=$(sbatch --parsable --export=ALL \
 --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 \
 --time=01:00:00 --dependency="afterok:$JP:$JD:$JI" \
 --job-name=P3_CPU_REPORT_RECOVERY \
 --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" \
 "$RECOVERY/job.sbatch" report)
JR="${JR%%;*}"
printf '%s\n' "$OLD" > "$OUT/REPORT_BEFORE_RECOVERY_JOBID.txt"
printf '%s\n' "$JR" > "$OUT/REPORT_JOBID.txt"
scancel "$OLD"
echo "RETRY_TASK153=$JP"
echo "QUALIFIED_REPORT=$JR"
echo "P3_RECOVERY_SUBMITTED"
