#!/bin/bash
set -euo pipefail
: "${WORK:?WORK non defini}"
export KIT
KIT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OUT="$WORK/PARTIII_P11_COST_AUDIT_RUN_V1_20261222"
export PYTHON
PYTHON=$(command -v python3)
(cd "$KIT"; sha256sum -c SHA256SUMS)
test -f "$WORK/PARTIII_P1_V3_FULL_RUN_V1_20261215/FINAL/MANIFEST.json"
test -f "$WORK/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/MANIFEST.json"
test -f "$WORK/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL/MANIFEST.json"
test -f "$WORK/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL/MANIFEST.json"
test -f "$WORK/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220/FINAL/MANIFEST.json"
test -f "$WORK/Part_III_FINAL_STAGING_V1/_release/RELEASE.sha256"
: "${STORE:?STORE non defini}"
test ! -e "$OUT/FINAL"
mkdir -p "$OUT/logs"
# Refuse to submit another instance while an existing job is active.
ACTIVE=$(squeue -h -u "$USER" -o '%i|%j')
if printf '%s\n' "$ACTIVE" | awk -F'|' '$2=="P3_P11_COST" {found=1} END {exit !found}'; then
    echo "P11_JOB_ALREADY_ACTIVE"; exit 1
fi
J=$(sbatch --parsable --export=ALL --account=fdb@cpu --partition=cpu_p1     --cpus-per-task=1 --time=03:00:00 --job-name=P3_P11_COST     --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" "$KIT/job.sbatch")
J="${J%%;*}"
[[ "$J" =~ ^[0-9]+$ ]]
printf '%s\n' "$J" > "$OUT/JOBID.txt"
printf '%s\n' "$J" >> "$OUT/JOB_HISTORY.txt"
echo "P11_JOB=$J"
echo "OUT=$OUT"
