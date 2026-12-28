#!/bin/bash
set -euo pipefail
die() { echo "STOP: $*" >&2; exit 1; }
: "${WORK:?WORK non defini}"
export KIT
KIT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OUT="$WORK/PARTIII_P10_INTERFACE_RUN_V1_20261222"
export PYTHON
PYTHON=$(command -v python3) || die "python3 introuvable"
(cd "$KIT"; sha256sum -c SHA256SUMS)
[ -f "$WORK/Part_III_FINAL_STAGING_V1/_release/RELEASE.sha256" ] || die "release introuvable"
[ -f "$WORK/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/MANIFEST.json" ] || die "P2 direct introuvable"
[ -f "$WORK/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL/MANIFEST.json" ] || die "P2 reference introuvable"
[ -f "$WORK/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220/FINAL/MANIFEST.json" ] || die "P3 final introuvable"
[ ! -e "$OUT/FINAL" ] || die "P10 FINAL existe deja"
mkdir -p "$OUT/logs" "$OUT/chunks"
# Stop if a prior job is still active; do not query purged IDs directly.
ACTIVE=$(squeue -h -u "$USER" -o '%i|%T|%j')
if [ -f "$OUT/JOBID.txt" ]; then
    OLD=$(cat "$OUT/JOBID.txt")
    LINE=$(printf '%s\n' "$ACTIVE" | awk -F'|' -v id="$OLD" '$1==id {print;exit}')
    [ -z "$LINE" ] || die "job P10 deja actif : $LINE"
fi
LINE=$(printf '%s\n' "$ACTIVE" | awk -F'|' '$3=="P3_P10_INTERFACE" {print;exit}')
[ -z "$LINE" ] || die "job P10 deja actif : $LINE"
echo "========== P10 SUBMISSION =========="
J=$(sbatch --parsable --export=ALL \
    --account=fdb@cpu --partition=cpu_p1 --cpus-per-task=1 \
    --time=02:00:00 --job-name=P3_P10_INTERFACE \
    --output="$OUT/logs/%x_%j.out" --error="$OUT/logs/%x_%j.err" \
    "$KIT/job.sbatch")
J="${J%%;*}"
[[ "$J" =~ ^[0-9]+$ ]] || die "unexpected sbatch response: $J"
printf '%s\n' "$J" > "$OUT/JOBID.txt"
printf '%s\n' "$J" >> "$OUT/JOB_HISTORY.txt"
echo "P10_JOB=$J"
echo "OUT=$OUT"
echo "P10_INTERFACE_SUBMITTED"
