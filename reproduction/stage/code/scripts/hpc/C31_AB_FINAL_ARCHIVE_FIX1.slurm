#!/bin/bash
#SBATCH --job-name=C31_AB_ARC_FIX1
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --output=results/analysis/C31_AB_FINAL_ARCHIVE_FIX1_LOGS/%x_%j.out
#SBATCH --error=results/analysis/C31_AB_FINAL_ARCHIVE_FIX1_LOGS/%x_%j.err

set -euo pipefail
set -o noclobber

cd "$WORK/Part_III"

FREEZE="results/analysis/C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1"

STAGE="$SCRATCH/Part_III_ARCHIVE_STAGING"

NAME="C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1.tar"

ARCHIVE="$STAGE/$NAME"

PARTIAL="$ARCHIVE.partial.${SLURM_JOB_ID}"

echo "========== DESTINATION PREFLIGHT =========="

hostname

test -d "$STAGE"
test -w "$STAGE"

test ! -e "$ARCHIVE"
test ! -e "$ARCHIVE.sha256"
test ! -e "$PARTIAL"

df -h "$STAGE"

echo "SCRATCH_DESTINATION_PASS"

echo "========== SOURCE INTEGRITY =========="

sha256sum -c --quiet "$FREEZE/SOURCES.sha256"

echo "SOURCE_INTEGRITY_PASS"

echo "========== INVENTORY =========="

test "$(wc -l < "$FREEZE/FILES.txt")" -eq 16163

echo "INVENTORY_PASS"

echo "========== ARCHIVE CREATION =========="

tar \
    --create \
    --dereference \
    --no-recursion \
    --verbatim-files-from \
    --file="$PARTIAL" \
    --files-from="$FREEZE/FILES.txt"

echo "ARCHIVE_CREATED"

echo "========== ARCHIVE INVENTORY CHECK =========="

tar -tf "$PARTIAL" | diff - "$FREEZE/FILES.txt"

echo "ARCHIVE_INVENTORY_PASS"

echo "========== CONTENT COMPARISON =========="

tar \
    --compare \
    --dereference \
    --file="$PARTIAL"

echo "ARCHIVE_CONTENT_PASS"

echo "========== FINAL SOURCE INTEGRITY =========="

sha256sum -c --quiet "$FREEZE/SOURCES.sha256"

echo "SOURCE_INTEGRITY_REPLAY_PASS"

echo "========== SHA256 =========="

DIGEST=$(sha256sum "$PARTIAL" | awk '{print $1}')

[[ "$DIGEST" =~ ^[0-9a-f]{64}$ ]]

mv -n "$PARTIAL" "$ARCHIVE"

test ! -e "$PARTIAL"
test -s "$ARCHIVE"

printf '%s  %s\n' "$DIGEST" "$NAME" \
    > "$ARCHIVE.sha256"

(
cd "$STAGE"
sha256sum -c "$NAME.sha256"
)

ls -lh "$ARCHIVE" "$ARCHIVE.sha256"

echo "ARCHIVE_SHA256 $DIGEST"
echo "SCRATCH_ARCHIVE_CERTIFIED_PASS"
echo "READY_FOR_STORE_TRANSFER"
echo "NO_TRAINING_PERFORMED"
echo "NO_SOURCE_FILES_DELETED"

