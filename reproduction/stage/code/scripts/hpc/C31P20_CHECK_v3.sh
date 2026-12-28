#!/bin/bash
cd "$WORK/Part_III" || return 2 2>/dev/null || exit 2
DIR=results/analysis/C31_pilot20_v3
IDS="$DIR/C31P20_JOB_ID_v3.txt"
if [[ ! -f "$IDS" ]]; then echo 'No job ID file: campaign not submitted';exit 0;fi
jid=$(cat "$IDS")
echo "========== C31 V3 ID $jid =========="
squeue -j "$jid" -o '%i %j %T %M %R' || true
echo '========== SLURM STATE COUNTS =========='
sacct -j "$jid" -X -n -P --format=State | sort | uniq -c || true
echo '========== NONCOMPLETED ARRAY TASKS =========='
sacct -j "$jid" -X -n -P --format=JobID,State,ExitCode | grep -v 'COMPLETED' | tail -n 50 || true
echo '========== LOG ERRORS =========='
find "$DIR/slurm_logs" -type f -name '*.err' -print0 2>/dev/null | xargs -0 -r grep -lE 'Traceback|RuntimeError|Error:|Killed|TIME LIMIT' | head -n 30 || true
echo '========== SCIENTIFIC PROGRESS =========='
python code/scripts/analysis/c31_pilot20_summary_v3.py || true
