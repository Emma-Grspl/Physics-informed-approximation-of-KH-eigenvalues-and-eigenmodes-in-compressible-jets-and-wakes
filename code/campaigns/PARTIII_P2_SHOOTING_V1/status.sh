#!/bin/bash
set -euo pipefail
: "${WORK:?WORK is not defined}"
OUT="$WORK/PARTIII_P2_SHOOTING_RUN_V1_20261219"
JOBS=()
for name in PILOT GATE FULL REPORT; do
    if [ -f "$OUT/${name}_JOBID.txt" ]; then
        JOBS+=("$(cat "$OUT/${name}_JOBID.txt")")
    fi
done
echo "========== SLURM SUMMARY =========="
if [ "${#JOBS[@]}" -gt 0 ]; then
    IDS=$(IFS=,; echo "${JOBS[*]}")
    sacct -X -n -P -j "$IDS" --format=JobID,State,ExitCode |
        awk -F'|' '{n[$2]++} END {for (s in n) print s,n[s]}'
    echo "========== ABNORMAL TASKS =========="
    sacct -X -n -P -j "$IDS" --format=JobID,State,ExitCode |
        awk -F'|' '$2 !~ /^(COMPLETED|RUNNING|PENDING|CONFIGURING|COMPLETING)$/ {print}'
fi
echo "========== PROGRESS AND RESULTS =========="
python3 -B - "$OUT" <<'PY'
import csv,json,sys
from collections import Counter
from pathlib import Path
out=Path(sys.argv[1]);p=json.loads((out/'PLAN.json').read_text())
done=0;counts=Counter();chunks=0
for f in sorted((out/'chunks').glob('[0-9][0-9][0-9][0-9]/RESULT.json')):
    z=json.loads(f.read_text());done+=len(z['results']);chunks+=1
    counts.update(x['cert']['status'] for x in z['results'])
print('COMMITTED_TASKS',chunks,'/',len(p['tasks']))
print('PHYSICAL_ATTEMPTS',done,'/',p['physical_count'])
print('PROGRESS',f'{100*done/p["physical_count"]:.2f}%')
print('LOGICAL_PLAN',p['logical_count'],'EXACT_ALIASES',p['exact_aliases'])
print('CERTIFICATION_COUNTS',json.dumps(dict(counts),sort_keys=True))
gate=out/'PILOT_GATE.json'
print('PILOT_GATE',json.loads(gate.read_text())['status'] if gate.is_file() else 'NOT_YET_AVAILABLE')
final=out/'FINAL'
if (final/'MANIFEST.json').is_file():
    m=json.loads((final/'MANIFEST.json').read_text())
    print(json.dumps(m,indent=2,sort_keys=True))
    with (final/'SUMMARY.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            print(r['model'],r['method'],r['seed'],'JOINT',r['joint_pass'],'/',r['n'],'SPECTRAL',r['spectral_pass'])
else:
    print('FINAL_REPORT_NOT_YET_AVAILABLE')
PY
