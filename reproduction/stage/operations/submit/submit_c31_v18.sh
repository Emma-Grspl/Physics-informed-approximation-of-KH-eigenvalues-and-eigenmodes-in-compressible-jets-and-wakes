#!/bin/bash
# C31 V18: independent classical certification of exactly 23 replaced B coordinates.
cd "$WORK/Part_III" || exit 2
BASE="results/analysis/C31_V18_B23_CLASSICAL_REPLACEMENT_V1"
SRC="code/scripts/analysis/c31_oracle_certify_v18.py"
SLURM="code/scripts/hpc/C31_ORACLE_CERTIFY_V18.slurm"
if [ ! -f "$SRC" ] || [ ! -f "$SLURM" ]; then
  echo 'STOP: V18 scripts missing' >&2
  exit 2
fi
python -B "$SRC" --preflight || { echo 'STOP: V18 preflight failed' >&2; exit 2; }
if [ -e "$BASE/submission_v18.txt" ]; then
  echo 'STOP: submission_v18.txt already exists; refusing duplicate submission' >&2
  exit 2
fi
mkdir -p "$BASE/logs" || exit 2
JOB=$(sbatch --parsable --array=0-22%2 \
    --output="$PWD/$BASE/logs/%A_%a.out" \
    --error="$PWD/$BASE/logs/%A_%a.err" "$SLURM")
RC=$?
if [ "$RC" -ne 0 ]; then echo "STOP: sbatch failure $RC" >&2; exit 2; fi
JOB="${JOB%%;*}"
case "$JOB" in ''|*[!0-9]*) echo "STOP: invalid job ID $JOB" >&2; exit 2;; esac
printf '%s\n' "$JOB" > "$BASE/submission_v18.txt"
echo "SUBMITTED V18 job=$JOB tasks=23 max_parallel=2"
squeue -j "$JOB" -o '%.18i %.12j %.2t %.10M %.3D %.20R'
echo '===== ACCOUNTING (when available) ====='
sacct -X -j "$JOB" --format=JobID,JobName,State,ExitCode,Elapsed -P | tail -10
