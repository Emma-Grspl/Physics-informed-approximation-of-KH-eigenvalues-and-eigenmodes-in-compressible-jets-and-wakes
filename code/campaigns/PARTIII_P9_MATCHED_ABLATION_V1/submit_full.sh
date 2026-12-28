#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e "$OUT/FULL_JOBID.txt"
"$PYTHON" -B "$KIT/control.py" pilot-gate --out "$OUT" --prep "$PREP"
J=$(sbatch --parsable --export=ALL --account=fdb@v100 --partition=gpu_p13 --gres=gpu:1 --cpus-per-task=4 --time=06:00:00 --array=0-8%3 --job-name=P3_P9_FULL --output="$OUT/logs/%x_%A_%a.out" --error="$OUT/logs/%x_%A_%a.err" "$KIT/job.sbatch" full)
J="${J%%;*}";[[ "$J" =~ ^[0-9]+$ ]]
echo "$J" > "$OUT/FULL_JOBID.txt";echo "P9_FULL_JOB=$J"
