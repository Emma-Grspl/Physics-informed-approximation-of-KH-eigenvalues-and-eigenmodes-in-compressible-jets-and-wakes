#!/bin/bash
cd "$WORK/Part_III" || exit 1
DIR=results/learning/global_pinn/A42_offgrid_v1
IDS="$DIR/A42TEST_job_ids.tsv"
[[ -f "$IDS" ]] || { echo "Missing $IDS"; exit 1; }
echo '========= IDS =========';cat "$IDS"
echo '========= SACCT ========='
while IFS=$'\t' read -r stage jid;do
 [[ "$stage" == stage || -z "$jid" ]] && continue
 echo "---- $stage ($jid) ----"
 sacct -j "$jid" -X -P --format=JobID%20,JobName%22,State%28,ExitCode,Elapsed
 done < "$IDS"
echo '========= QUEUE ========='
squeue -u "$USER" -o '%.20i %.24j %.12T %.28R' | grep -E 'JOBID|A42TEST' || true
echo '========= FAILURES (if any) ========='
find "$DIR/slurm_logs" -maxdepth 1 -name '*.err' -type f -print0 2>/dev/null | xargs -0 -r grep -lE 'Traceback|RuntimeError|FAILED|Error:' | head -15 || true
echo '========= CLASSICAL QC ========='
python - <<'PY'
import json
from pathlib import Path
for path in [Path('results/classical/A42_offgrid_v1/audit.json'),Path('results/learning/global_pinn/A42_offgrid_v1/acceptance.json')]:
 if path.is_file():
  try:
   d=json.loads(path.read_text());print(path, d.get('status'), d.get('scientific_status'),d.get('stress_status'))
   if 'primary' in d:print('PRIMARY:',d['primary']);print('STRESS:',d['stress'])
   if 'failures' in d:print('FAILURES:',d['failures'][:10])
  except Exception as e: print(path,'INVALID',repr(e))
 else:print(path,'PENDING')
PY
