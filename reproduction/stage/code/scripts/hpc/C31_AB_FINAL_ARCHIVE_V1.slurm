#!/bin/bash
#SBATCH --job-name=C31_AB_ARCHIVE
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=results/analysis/C31_AB_FINAL_ARCHIVE_V1_LOGS/%x_%j.out
#SBATCH --error=results/analysis/C31_AB_FINAL_ARCHIVE_V1_LOGS/%x_%j.err

set -euo pipefail
set -o noclobber

cd "$WORK/Part_III"

FREEZE="results/analysis/C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1"

DEST="$STORE/Part_III_ARCHIVES"

NAME="C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1.tar"

ARCHIVE="$DEST/$NAME"

PARTIAL="$ARCHIVE.partial.${SLURM_JOB_ID}"

test ! -e "$ARCHIVE"
test ! -e "$ARCHIVE.sha256"
test ! -e "$PARTIAL"

echo "========== SOURCE INTEGRITY =========="

sha256sum -c --quiet "$FREEZE/SOURCES.sha256"

echo "SOURCE_INTEGRITY_PASS"

echo "========== INVENTORY VALIDATION =========="

python3 -B - "$FREEZE/FILES.txt" <<'PY'
from pathlib import Path
import sys

root = Path.cwd().resolve()

files = [
    Path(s)
    for s in Path(sys.argv[1]).read_text().splitlines()
]

assert len(files) == len(set(files))
assert len(files) == 16163

for p in files:

    assert not p.is_absolute(), p
    assert p.is_file(), p
    assert p.resolve().is_relative_to(root), p

size = sum(p.stat().st_size for p in files)

print("INVENTORY_FILES", len(files))
print("INVENTORY_SIZE_GIB", size / 1024**3)
print("INVENTORY_PASS")

PY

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
cd "$DEST"
sha256sum -c "$NAME.sha256"
)

echo "========== FINAL ARCHIVE =========="

ls -lh "$ARCHIVE" "$ARCHIVE.sha256"

echo "ARCHIVE_SHA256 $DIGEST"

echo "FINAL_AB_ARCHIVE_PASS"
echo "BASELINES_PRESERVED"
echo "ALL_ABLATIONS_PRESERVED"
echo "NO_TRAINING_PERFORMED"
echo "NO_SOURCE_FILES_DELETED"

