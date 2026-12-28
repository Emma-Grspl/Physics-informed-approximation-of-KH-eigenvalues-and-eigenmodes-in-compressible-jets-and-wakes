#!/bin/bash
cd "$WORK/Part_III" || exit 1
OUT=results/analysis/C31_b34_matching_polish_v5
IDS="$OUT/job_id_v5.txt"
if [[ ! -f "$IDS" ]]; then echo 'No V5 job ID yet';exit 0;fi
jid=$(cat "$IDS")
echo "========== V5 JOB $jid =========="
sacct -j "$jid" -X -P --format=JobID%18,JobName%15,State%22,ExitCode,Elapsed || true
squeue -j "$jid" -o '%i %j %T %R' 2>/dev/null || true
for i in 0 1 2 3 4; do
  case "$i" in 0) id=24;;1) id=25;;2) id=26;;3) id=37;;4) id=38;;esac
  file="$OUT/points/C31_B_MATCH_$(printf '%03d' "$id")_v5.json"
  if [[ -s "$file" ]]; then echo "POINT $id DONE"; else echo "POINT $id NOT_YET_REPORTED";fi
done
echo '========== LOG ERRORS =========='
find "$OUT/slurm_logs" -maxdepth 1 -name '*.err' -type f -exec grep -H -E 'Traceback|RuntimeError|Error:|Killed' {} + 2>/dev/null || true
