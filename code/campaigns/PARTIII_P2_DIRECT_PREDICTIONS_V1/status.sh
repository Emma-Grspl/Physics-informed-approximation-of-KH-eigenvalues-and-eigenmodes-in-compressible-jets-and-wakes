#!/bin/bash
set -euo pipefail
OUT="$WORK/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218"
JS=$(cat "$OUT/SMOKE_JOBID.txt")
JA=$(cat "$OUT/INFERENCE_JOBID.txt")
JR=$(cat "$OUT/REPORT_JOBID.txt")
echo "========== SLURM =========="
sacct -X -j "$JS,$JA,$JR" \
    --format=JobID,JobName,State,ExitCode,Elapsed
echo "========== INFERENCE OUTPUTS =========="
python3 -B - "$OUT" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
files = sorted((root/'chunks').glob('[0-9][0-9][0-9]/RESULT.json'))
count = 0
errors = 0
for f in files:
    z = json.loads(f.read_text())
    print(z['model']['model'], z['model']['seed'], z['n'], z['counts'])
    count += z['n']
    errors += z['counts'].get('PREDICTION_ERROR', 0)
print('COMMITTED_MODEL_GROUPS', len(files), '/ 9')
print('RECORDED_DIRECT_OUTPUTS', count, '/ 9000')
print('RECORDED_PREDICTION_ERRORS', errors)
PY
echo "========== MODEL CHECK LOG =========="
for f in "$OUT/logs/P3_P2_MODEL_CHECK_${JS}.out" "$OUT/logs/P3_P2_MODEL_CHECK_${JS}.err"; do
    if [ -f "$f" ]; then
        echo "FILE=$f"
        tail -n 25 "$f"
    fi
done
echo "========== FINAL RESULTS =========="
if [ -f "$OUT/FINAL/MANIFEST.json" ]; then
    python3 -B - "$OUT/FINAL" <<'PY'
import csv
import json
import sys
from pathlib import Path
r = Path(sys.argv[1])
print(json.dumps(json.loads((r/'MANIFEST.json').read_text()), indent=2))
with (r/'SUMMARY.csv').open() as f:
    for row in csv.DictReader(f):
        print(row['model'], row['seed'], 'JOINT', row['joint_pass'], '/', row['n'], 'SPECTRAL', row['spectral_pass'], 'ERRORS', row['prediction_errors'])
PY
else
    echo "FINAL_RESULTS_NOT_YET_AVAILABLE"
fi
