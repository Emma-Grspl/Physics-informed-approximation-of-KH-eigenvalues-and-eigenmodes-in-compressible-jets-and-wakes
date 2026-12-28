#!/bin/bash
set -euo pipefail
KIT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OUT="$WORK/PARTIII_P11_COST_AUDIT_RUN_V1_20261222"
ARC="$WORK/PARTIII_P11_COST_AUDIT_REVIEW_V1.tar.gz"
test ! -e "$ARC"; test ! -e "$ARC.sha256"
(cd "$KIT"; sha256sum -c SHA256SUMS)
python3 -B - "$OUT/FINAL" <<'PYCODE'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);m=json.loads((p/'MANIFEST.json').read_text())
assert m['status']=='P11_COST_AUDIT_COMPLETE_WITH_DECLARED_COVERAGE',m['status']
assert set(m['artifacts'])=={f.name for f in p.iterdir() if f.is_file() and f.name!='MANIFEST.json'}
for n,h in m['artifacts'].items():
    assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
print('P11_ARTIFACT_SHA_PASS',len(m['artifacts']))
PYCODE
TMP=$(mktemp "$WORK/.P11_REVIEW.XXXXXX")
trap 'rm -f -- "$TMP"' EXIT
tar -czf "$TMP" -C "$WORK" "PARTIII_P11_COST_AUDIT_RUN_V1_20261222/FINAL" "PARTIII_P11_COST_AUDIT_RUN_V1_20261222/logs" "PARTIII_P11_COST_AUDIT_RUN_V1_20261222/JOBID.txt" "PARTIII_P11_COST_AUDIT_RUN_V1_20261222/JOB_HISTORY.txt" "PARTIII_P11_COST_AUDIT_V1"
tar -tzf "$TMP" >/dev/null
mv -- "$TMP" "$ARC"
(cd "$WORK"; sha256sum "PARTIII_P11_COST_AUDIT_REVIEW_V1.tar.gz" > "PARTIII_P11_COST_AUDIT_REVIEW_V1.tar.gz.sha256"; sha256sum -c "PARTIII_P11_COST_AUDIT_REVIEW_V1.tar.gz.sha256")
ls -lh "$ARC"
echo "P11_REVIEW_ARCHIVE_READY"
