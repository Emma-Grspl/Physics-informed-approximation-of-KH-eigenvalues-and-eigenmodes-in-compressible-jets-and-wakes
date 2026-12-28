#!/bin/bash
set -euo pipefail
OUT="$WORK/PARTIII_P4_P5_P6_POSTPROCESS_RUN_V1_20261222"
J=$(cat "$OUT/JOBID.txt")
echo "========== SLURM =========="
sacct -X -j "$J" --format=JobID,JobName%28,State,ExitCode,Elapsed
echo "========== LOGS =========="
for E in out err; do
    F="$OUT/logs/P3_P456_POST_$J.$E"
    if [ -f "$F" ]; then echo "FILE=$F"; tail -n 40 "$F"; fi
done
if [ -f "$OUT/FINAL/MANIFEST.json" ]; then
    python3 -B - "$OUT/FINAL/MANIFEST.json" <<'PYCODE'
import json,sys
m=json.load(open(sys.argv[1]))
print(json.dumps({k:v for k,v in m.items() if k not in ('artifacts','source_manifests','limitations','scope','thresholds')},indent=2))
PYCODE
    echo "P456_FINAL_REPORT_AVAILABLE"
else
    echo "P456_FINAL_REPORT_NOT_YET_AVAILABLE"
fi
