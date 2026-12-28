#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
(cd "$KIT"; sha256sum -c SHA256SUMS)
"$PYTHON" -B "$KIT/control.py" prepare --out "$OUT" --prep "$PREP"
J=$(sbatch --parsable --export=ALL --account=fdb@v100 --partition=gpu_p13 --gres=gpu:1 --cpus-per-task=4 --time=00:40:00 --array=0,3,6%3 --job-name=P3_P9_PILOT --output="$OUT/logs/%x_%A_%a.out" --error="$OUT/logs/%x_%A_%a.err" "$KIT/job.sbatch" pilot)
J="${J%%;*}";[[ "$J" =~ ^[0-9]+$ ]]
echo "$J" > "$OUT/PILOT_JOBID.txt";echo "P9_PILOT_JOB=$J";echo "OUT=$OUT"
