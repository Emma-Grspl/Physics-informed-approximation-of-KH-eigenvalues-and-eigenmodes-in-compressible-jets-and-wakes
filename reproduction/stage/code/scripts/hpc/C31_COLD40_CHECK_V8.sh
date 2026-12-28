#!/bin/bash
cd "$WORK/Part_III" || { echo 'ERROR: project missing' >&2; return 2 2>/dev/null || exit 2; }
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
DIR=results/analysis/C31_cold40_v8
IDS="$DIR/JOB_IDS_V8.tsv"
if [[ ! -f "$IDS" ]]; then echo 'C31 V8 not submitted'; return 0 2>/dev/null || exit 0; fi
echo '========== C31 V8 JOB IDS =========='
cat "$IDS"
tail -n +2 "$IDS" | while IFS=$'\t' read -r stage jid; do
  [[ "$jid" =~ ^[0-9]+$ ]] || continue
  echo "========== $stage $jid =========="
  sacct -j "$jid" -X -P --format=JobID,State,ExitCode,Elapsed 2>/dev/null | tail -n 8 || true
done
echo '========== CURRENT QUEUE =========='
squeue -u "$USER" | grep -E 'C31C40V8|JOBID' || true
echo '========== ERRORS =========='
find "$DIR/slurm_logs" -name '*.err' -type f -print0 2>/dev/null | xargs -0 -r grep -lE 'Traceback|RuntimeError|Error:|TIME LIMIT|Killed' | head -20 || true
echo '========== REPORT =========='
python code/scripts/analysis/c31_cold40_summary_v8.py
