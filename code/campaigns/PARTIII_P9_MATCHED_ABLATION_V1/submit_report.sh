#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e "$OUT/REPORT_JOBID.txt"
"$PYTHON" -B "$KIT/control.py" train-gate --out "$OUT" --prep "$PREP"
J=$(sbatch --parsable --export=ALL --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 --time=03:00:00 --job-name=P3_P9_REPORT --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" "$KIT/job.sbatch" report)
J="${J%%;*}";[[ "$J" =~ ^[0-9]+$ ]]
echo "$J" > "$OUT/REPORT_JOBID.txt";echo "P9_REPORT_JOB=$J"
