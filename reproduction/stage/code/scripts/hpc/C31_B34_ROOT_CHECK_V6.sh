#!/bin/bash
cd "$WORK/Part_III" || exit 1
OUT=results/analysis/C31_b34_root_acceptance_v6
IDS="$OUT/job_id_v6.txt"
if [[ ! -s "$IDS" ]]; then echo 'No V6 job ID yet'; exit 0; fi
jid=$(cat "$IDS")
echo "========== V6 JOB $jid =========="
sacct -j "$jid" -X -P --format=JobID%18,JobName%15,State%22,ExitCode,Elapsed || true
squeue -j "$jid" -o '%i %j %T %R' 2>/dev/null || true
for id in 25 26; do
  file="$OUT/points/C31_B_MATCH_$(printf '%03d' "$id")_v6.json"
  if [[ -s "$file" ]]; then echo "POINT $id DONE"; else echo "POINT $id NOT_YET_REPORTED"; fi
done
echo '========== LOG ERRORS =========='
find "$OUT/slurm_logs" -maxdepth 1 -name '*.err' -type f -exec grep -H -E 'Traceback|RuntimeError|Error:|Killed' {} + 2>/dev/null || true
