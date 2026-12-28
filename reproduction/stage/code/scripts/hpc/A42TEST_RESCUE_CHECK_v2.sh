#!/bin/bash
cd "$WORK/Part_III" || exit 2
IDS=results/learning/global_pinn/A42_offgrid_rescue_v2/A42TEST_RESCUE_job_ids_v2.tsv
LOGS=results/learning/global_pinn/A42_offgrid_rescue_v2/slurm_logs
echo '======= IDS ======='
if [[ ! -f "$IDS" ]];then echo 'No V2 submission yet';exit 0;fi
cat "$IDS"
echo '======= SACCT ======='
while IFS=$'\t' read -r stage jid;do
 [[ "$stage" == 'stage' || -z "$jid" ]] && continue
 echo "--- $stage ($jid) ---"
 sacct -j "$jid" -X -P --format=JobID%22,State%30,ExitCode,Elapsed
 done < "$IDS"
echo '======= SLURM ERRORS ======='
find "$LOGS" -maxdepth 1 -type f -name '*.err' -print0 2>/dev/null | xargs -0 -r grep -lE 'Traceback|RuntimeError|FAILED|Error:' | while IFS= read -r f;do echo "--- $f ---";tail -n 30 "$f";done
echo '======= REPORTS ======='
for x in results/classical/A42_offgrid_rescue_v2/audit.json results/learning/global_pinn/A42_offgrid_rescue_v2/acceptance.json;do
 if [[ -f "$x" ]];then echo "FOUND $x";else echo "PENDING $x";fi
done
