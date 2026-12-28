#!/bin/bash
set -euo pipefail
: "${WORK:?}"
OUT="$WORK/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220"
JOBS=()
for name in SMOKE DIRECT INIT PILOT GATE FULL REPORT; do
    if [ -f "$OUT/${name}_JOBID.txt" ]; then
        JOBS+=("$(cat "$OUT/${name}_JOBID.txt")")
    fi
done
if [ "${#JOBS[@]}" -gt 0 ]; then
    IDS=$(IFS=,; echo "${JOBS[*]}")
    echo "========== SLURM =========="
    sacct -X -n -P -j "$IDS" --format=JobID,State,ExitCode |
        awk -F'|' '{n[$2]++} END {for(s in n) print s,n[s]}'
    echo "========== ABNORMAL TASKS =========="
    sacct -X -n -P -j "$IDS" --format=JobID,State,ExitCode |
        awk -F'|' '$2 !~ /^(COMPLETED|RUNNING|PENDING|CONFIGURING|COMPLETING)$/ {print}'
fi
python3 -B - "$OUT" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]);p=json.loads((out/'PLAN.json').read_text())
print('========== COUNTS ==========')
print(json.dumps(json.loads((out/'COUNTS.json').read_text()),indent=2,sort_keys=True))
for family,total in [('direct',9),('init',18),('shooting',len(p['shooting_tasks']))]:
    fs=list((out/family).glob('[0-9]*/RESULT.json'))
    print('COMMITTED',family,len(fs),'/',total)
for name in ['SMOKE_PASS.json','PILOT_GATE.json']:
    f=out/name
    print(name,json.loads(f.read_text())['status'] if f.exists() else 'NOT_YET_AVAILABLE')
final=out/'FINAL'
if (final/'MANIFEST.json').is_file():
    m=json.loads((final/'MANIFEST.json').read_text());m.pop('chunks',None)
    print(json.dumps(m,indent=2,sort_keys=True))
else:print('FINAL_REPORT_NOT_YET_AVAILABLE')
PY
