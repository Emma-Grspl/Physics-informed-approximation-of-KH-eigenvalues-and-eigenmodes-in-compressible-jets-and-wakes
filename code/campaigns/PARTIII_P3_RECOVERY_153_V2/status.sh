#!/bin/bash
set -euo pipefail
OUT="$WORK/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220"
JOB=$(cat "$OUT/P3_RECOVERY_V2_JOBID.txt")
echo "========== JOB =========="
sacct -X -j "$JOB" --format=JobID,JobName%24,State,ExitCode,Elapsed
echo "========== LOGS =========="
for EXT in out err; do
    F="$OUT/logs/P3_CPU_REC153_V2_${JOB}.$EXT"
    if [ -f "$F" ]; then echo "FILE=$F"; tail -n 40 "$F"; fi
done
python3 -B - "$OUT" <<'PY'
from pathlib import Path
import json,sys
o=Path(sys.argv[1])
for family,n in [("direct",9),("init",18),("shooting",217)]:
    print("COMMITTED",family,len(list((o/family).glob("[0-9]*/RESULT.json"))),"/",n)
f=o/"FINAL/MANIFEST.json"
if f.is_file():
    m=json.loads(f.read_text())
    print(json.dumps({k:m.get(k) for k in ("status","measured_shooting_calls","panel_logical_attempts","target_strict_replay_pass","target_certified_output_agreement_diagnostic","matched_sensitivity")},indent=2))
    print("FINAL_REPORT_AVAILABLE")
else:
    print("FINAL_REPORT_NOT_YET_AVAILABLE")
PY
