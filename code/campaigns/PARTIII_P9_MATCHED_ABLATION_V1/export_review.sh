#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
ARC="$WORK/PARTIII_P9_MATCHED_ABLATION_REVIEW_V1.tar.gz"
test ! -e "$ARC";test ! -e "$ARC.sha256"
"$PYTHON" -B "$KIT/control.py" status --out "$OUT" --prep "$PREP"
test -f "$OUT/FINAL/MANIFEST.json"
# Compact review: keep original checkpoints and full arrays on Jean Zay for the later migration.
TMP=$(mktemp "$WORK/.P9_REVIEW.XXXXXX")
trap 'rm -f -- "$TMP"' EXIT
cd "$WORK"
NAME=$(basename "$OUT")
tar -czf "$TMP" --exclude='*.pt' --exclude='PREDICTIONS.npz' --exclude='*/.*'     "$NAME" "$(basename "$KIT")" "$(basename "$PREP")/MANIFEST.json"
tar -tzf "$TMP" >/dev/null
mv "$TMP" "$ARC"
sha256sum "$(basename "$ARC")" > "$(basename "$ARC").sha256"
sha256sum -c "$(basename "$ARC").sha256"
ls -lh "$ARC"
echo P9_REVIEW_READY
