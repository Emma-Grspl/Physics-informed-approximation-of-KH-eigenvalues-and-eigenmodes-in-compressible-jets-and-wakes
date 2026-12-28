#!/bin/bash
set -euo pipefail
die() { echo "STOP: $*" >&2; exit 1; }
: "${WORK:?WORK non defini}"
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
[ -f "$OUT/PLAN.json" ] || die "P3 run introuvable"
[ ! -e "$OUT/FINAL" ] || die "FINAL existe deja; ne pas relancer"
printf '%s  %s\n' '0a1d7fd10c7ece4661208e21b03ab66f7d952ff316f17d54e0f690d6b0048a8c' "$KIT/bench.py" | sha256sum -c -
MODE=retry-report
"$PYTHON" -B - "$OUT" <<'PY'
import json,sys
from pathlib import Path
o=Path(sys.argv[1])
p=json.loads((o/"PLAN.json").read_text())
def stop_if(x,msg):
    if x: raise SystemExit("STOP: "+msg)
stop_if(p["shooting_tasks"][153]!=[593,594,595,596],"mapping change")
for family,n,width in [("direct",9,3),("init",18,3),("shooting",217,4)]:
    missing=[i for i in range(n) if not (o/family/f"{i:0{width}d}"/"RESULT.json").is_file()]
    stop_if(bool(missing) and not (family=="shooting" and missing==[153]),f"{family} missing {missing}")
    print("COMMITTED",family,n-len(missing),"/",n)
stop_if(not (o/"SMOKE_PASS.json").is_file() or not (o/"PILOT_GATE.json").is_file(),"gates missing")
if (o/"shooting/0153").exists():
    f=o/"shooting/0153/RESULT.json"
    stop_if(not f.is_file(),"partial 0153 directory")
    stop_if(json.loads(f.read_text()).get("recovery",{}).get("policy")!="P3_TASK153_OBSERVED_TIMING_WITH_REPLAY_AUDIT_V2","unexpected existing 0153")
PY
if [ -f "$OUT/shooting/0153/RESULT.json" ]; then MODE=report; fi
# Inspect active jobs by user instead of querying purged Slurm job IDs.
ACTIVE=$(squeue -h -u "$USER" -o '%i|%T|%r|%j')
for file in TASK153_RETRY_JOBID.txt P3_RECOVERY_V2_JOBID.txt; do
    if [ -f "$OUT/$file" ]; then
        ID=$(cat "$OUT/$file")
        LINE=$(printf '%s\n' "$ACTIVE" | awk -F'|' -v id="$ID" '$1==id {print;exit}')
        [ -z "$LINE" ] || die "job deja actif: $LINE"
    fi
done
# Only cancel the obsolete, impossible report, never a healthy job.
OLD=$(cat "$OUT/REPORT_JOBID.txt")
LINE=$(printf '%s\n' "$ACTIVE" | awk -F'|' -v id="$OLD" '$1==id {print;exit}')
if [ -n "$LINE" ]; then
    IFS='|' read -r ID STATE REASON NAME <<< "$LINE"
    if [ "$STATE" = PENDING ] && [ "$REASON" = DependencyNeverSatisfied ] && [[ "$NAME" == P3_CPU_REPORT* ]]; then
        scancel "$ID"
        echo "OBSOLETE_REPORT_CANCELLED=$ID"
    else
        die "rapport deja actif: $LINE"
    fi
fi
echo "========== SUBMISSION $MODE =========="
JOB=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 \
    --time=04:00:00 --job-name=P3_CPU_REC153_V2 \
    --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" \
    "$RECOVERY/job.sbatch" "$MODE")
JOB="${JOB%%;*}"
[[ "$JOB" =~ ^[0-9]+$ ]] || die "unexpected sbatch response: $JOB"
printf '%s\n' "$JOB" > "$OUT/P3_RECOVERY_V2_JOBID.txt"
printf '%s\n' "$OLD" >> "$OUT/REPORT_REPLACEMENT_HISTORY.txt"
printf '%s\n' "$JOB" > "$OUT/REPORT_JOBID.txt"
echo "P3_RECOVERY_V2_JOB=$JOB"
echo "MODE=$MODE"
echo "P3_RECOVERY_V2_SUBMITTED"
