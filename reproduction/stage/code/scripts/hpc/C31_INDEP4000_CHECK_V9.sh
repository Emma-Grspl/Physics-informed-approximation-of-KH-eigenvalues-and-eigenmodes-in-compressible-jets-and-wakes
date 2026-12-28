#!/bin/bash
cd "$WORK/Part_III" || { echo 'Part_III missing' >&2;return 2 2>/dev/null || exit 2; }
BASE=results/analysis/C31_independent4000_v9
printf '========== ID FILES ==========\n'
for f in "$BASE"/slurm_ids/*.tsv;do
 [[ -f "$f" ]] || continue
 echo "--- $f";cat "$f"
 # One sacct invocation on all recorded IDs, clipped to recent 12 entries.
 ids=$(awk -F '\t' 'NR>1 && $NF~/^[0-9]+$/ {print $NF}' "$f" | tail -12 | paste -sd, -)
 if [[ -n "$ids" ]];then
   sacct -X -P -j "$ids" --format=JobID,JobName%18,State,ExitCode,Elapsed 2>/dev/null | tail -24 || true
 fi
done
printf '\n========== ACTIVE C31V9 JOBS ==========\n'
squeue -u "$USER" 2>/dev/null | grep -E 'C31V9|JOBID' || true
printf '\n========== ERRORS (LAST 12) ==========\n'
for f in $(find "$BASE/slurm_logs" -maxdepth 1 -type f -name '*.err' 2>/dev/null | sort | tail -12);do
 if grep -Eq 'Traceback|Exception|ERROR|Error' "$f";then
   echo "--- $f";tail -15 "$f"
 fi
done
printf '\n========== PROGRESS ==========\n'
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python -B code/scripts/analysis/c31_indep4000_summary_v9.py
