#!/bin/bash
set -u
cd "$WORK/Part_III" || exit 2
DIR=results/analysis/C31_onepoint_B34_projected_v2
IDS="$DIR/C31_ONEPOINT_job_ids.tsv"
echo '========== C31 ONEPOINT IDS =========='
if [[ ! -f "$IDS" ]]; then echo 'No jobs submitted';exit 0;fi
cat "$IDS"
echo '========== ACCOUNTING =========='
while IFS=$'\t' read -r br jid;do
 [[ "$br" == 'branch' || -z "$jid" ]] && continue
 echo "--- $br ($jid) ---"
 sacct -j "$jid" -X -P --format=JobID%20,JobName%22,State%25,ExitCode,Elapsed || true
 for ext in out err;do
  log="$DIR/slurm_logs/C31V2_${br}_${jid}.$ext"
  if [[ -f "$log" ]];then echo "--- $log ---";tail -n 24 "$log";fi
 done
done < "$IDS"
echo '========== REPORTS =========='
for f in "$DIR"/*_M0600_a0650.json;do
 [[ -f "$f" ]] && echo "FOUND $f" || true
done
