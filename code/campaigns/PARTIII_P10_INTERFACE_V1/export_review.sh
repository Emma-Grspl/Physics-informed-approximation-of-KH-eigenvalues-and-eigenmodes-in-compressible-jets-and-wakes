#!/bin/bash
set -euo pipefail
: "${WORK:?}"
KIT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RUN=PARTIII_P10_INTERFACE_RUN_V1_20261222
OUT="$WORK/$RUN"
NAME=PARTIII_P10_INTERFACE_REVIEW_V1.tar.gz
cd "$WORK"
[ -f "$OUT/FINAL/MANIFEST.json" ] || { echo "STOP: P10 FINAL absent" >&2; exit 1; }
[ ! -e "$NAME" ] || { echo "STOP: archive existe deja" >&2; exit 1; }
python3 -B - "$OUT" <<'PY'
import hashlib,json,sys
from pathlib import Path
o=Path(sys.argv[1]);m=json.loads((o/"FINAL/MANIFEST.json").read_text())
def verify(p,expected):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    if h.hexdigest()!=expected:raise RuntimeError("SHA "+str(p))
assert m["status"]=="P10_INTERFACE_SCORED_COMPLETE" and m["n_predictions"]==15900
verify(o/"NUMERICAL_FREEZE.json",m["numerical_freeze_sha256"])
verify(o/"PLAN.json",m["plan_sha256"])
for n,h in m["artifacts"].items():verify(o/"FINAL"/n,h)
freeze=json.loads((o/"NUMERICAL_FREEZE.json").read_text())
for i,h in freeze["chunks"].items():
    d=o/"chunks"/f"{int(i):03d}"
    verify(d/"RESULT.json",h["result_sha256"]);verify(d/"PREDICTIONS.npz",h["predictions_sha256"])
print("P10_ARTIFACT_AND_FULL_CHUNK_SHA_PASS",len(m["artifacts"]),len(freeze["chunks"]))
PY
tar -czf "$NAME" "$RUN/FINAL" "$RUN/PLAN.json" "$RUN/PLAN_SHA.json" "$RUN/NUMERICAL_FREEZE.json" "$RUN/logs" "$RUN/JOBID.txt" "$RUN/JOB_HISTORY.txt" "$RUN/chunks/"*/RESULT.json "$(basename "$KIT")"
sha256sum "$NAME" > "$NAME.sha256"
ls -lh "$NAME"
cat "$NAME.sha256"
echo "P10_REVIEW_ARCHIVE_READY"
