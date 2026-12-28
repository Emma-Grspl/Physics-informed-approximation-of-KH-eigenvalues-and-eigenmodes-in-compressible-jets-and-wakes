#!/bin/bash
set -euo pipefail
cd "$WORK/Part_III"
python code/scripts/analysis/c31_pilot20_preflight_v3.py
DIR=results/analysis/C31_pilot20_v3
if [[ -e "$DIR/C31P20_JOB_ID_v3.txt" ]] || compgen -G "$DIR/pointwise/*.json" >/dev/null; then
  echo 'Existing C31 V3 submission or results: refusing duplicate' >&2;exit 1
fi
mkdir -p "$DIR/slurm_logs"
# If sbatch rejects, leave no manifest and surface its error; Slurm itself is source of truth.
reply=$(sbatch --parsable code/scripts/hpc/C31P20_TASK_v3.slurm)
jid=${reply%%;*}
if [[ ! "$jid" =~ ^[0-9]+$ ]]; then echo "Invalid Slurm ID: $reply" >&2; exit 1; fi
printf '%s\n' "$jid" > "$DIR/C31P20_JOB_ID_v3.txt"
echo "C31P20 array submitted: $jid ; 40 points; concurrency 3; 6 hours per array task"
echo 'Check with: bash code/scripts/hpc/C31P20_CHECK_v3.sh'
