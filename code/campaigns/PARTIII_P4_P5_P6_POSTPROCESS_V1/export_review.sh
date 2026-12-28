#!/bin/bash
set -euo pipefail
KIT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OUT="$WORK/PARTIII_P4_P5_P6_POSTPROCESS_RUN_V1_20261222"
ARC="$WORK/PARTIII_P4_P5_P6_POSTPROCESS_REVIEW_V1.tar.gz"
test ! -e "$ARC"; test ! -e "$ARC.sha256"
(cd "$KIT"; sha256sum -c SHA256SUMS)
python3 -B - "$OUT/FINAL" <<'PYCODE'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);m=json.loads((p/'MANIFEST.json').read_text())
assert m['status']=='P456_POSTPROCESS_COMPLETE',m['status']
assert set(m['artifacts'])=={f.name for f in p.iterdir() if f.is_file() and f.name!='MANIFEST.json'}
for n,h in m['artifacts'].items():
    assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
print('P456_ARTIFACT_SHA_PASS',len(m['artifacts']))
PYCODE
TMP=$(mktemp "$WORK/.P456_REVIEW.XXXXXX")
trap 'rm -f -- "$TMP"' EXIT
tar -czf "$TMP" -C "$WORK" "PARTIII_P4_P5_P6_POSTPROCESS_RUN_V1_20261222/FINAL" "PARTIII_P4_P5_P6_POSTPROCESS_RUN_V1_20261222/logs" "PARTIII_P4_P5_P6_POSTPROCESS_RUN_V1_20261222/JOBID.txt" "PARTIII_P4_P5_P6_POSTPROCESS_RUN_V1_20261222/JOB_HISTORY.txt" "PARTIII_P4_P5_P6_POSTPROCESS_V1"
tar -tzf "$TMP" >/dev/null
mv -- "$TMP" "$ARC"
(cd "$WORK"; sha256sum "PARTIII_P4_P5_P6_POSTPROCESS_REVIEW_V1.tar.gz" > "PARTIII_P4_P5_P6_POSTPROCESS_REVIEW_V1.tar.gz.sha256"; sha256sum -c "PARTIII_P4_P5_P6_POSTPROCESS_REVIEW_V1.tar.gz.sha256")
ls -lh "$ARC"
echo "P456_REVIEW_ARCHIVE_READY"
