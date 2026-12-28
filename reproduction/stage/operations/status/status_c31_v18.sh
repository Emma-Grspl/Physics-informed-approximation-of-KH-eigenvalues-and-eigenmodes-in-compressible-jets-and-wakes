#!/bin/bash
cd "$WORK/Part_III" || exit 2
BASE="results/analysis/C31_V18_B23_CLASSICAL_REPLACEMENT_V1"
JOB_FILE="$BASE/submission_v18.txt"
if [ -f "$JOB_FILE" ]; then
  JOB=$(cat "$JOB_FILE")
  echo '===== SQUEUE (may be empty when the job is done) ====='
  squeue -j "$JOB" -o '%.18i %.12j %.2t %.10M %.3D %.20R' 2>/dev/null || true
  echo '===== SACCT ====='
  sacct -X -j "$JOB" --format=JobID,JobName,State,ExitCode,Elapsed -P
fi
echo '===== SCIENTIFIC V18 STATUS ====='
python -B code/scripts/analysis/c31_oracle_certify_v18.py --status
echo '===== END OF OUT LOGS ====='
find "$BASE/logs" -name '*.out' -type f -exec tail -n 3 {} \; 2>/dev/null | tail -30
echo '===== NONEMPTY ERR LOGS ====='
find "$BASE/logs" -name '*.err' -type f -size +0c \
  -exec sh -c 'echo === $1; tail -n 8 "$1"' _ {} \; 2>/dev/null | tail -70
