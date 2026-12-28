#!/bin/bash
set -euo pipefail
: "${WORK:?}"
OUT="$WORK/PARTIII_P10_INTERFACE_RUN_V1_20261222"
if [ ! -f "$OUT/JOBID.txt" ]; then echo "P10_NOT_SUBMITTED"; exit 1; fi
J=$(cat "$OUT/JOBID.txt")
echo "========== SLURM =========="
sacct -X -j "$J" --format=JobID,JobName%24,State,ExitCode,Elapsed
echo "========== LOGS =========="
for EXT in out err; do
    F="$OUT/logs/P3_P10_INTERFACE_${J}.$EXT"
    if [ -f "$F" ]; then echo "FILE=$F"; tail -n 25 "$F"; fi
done
python3 -B - "$OUT" <<'PY'
import json,csv,sys
from pathlib import Path
o=Path(sys.argv[1]);fs=list((o/"chunks").glob("[0-9]*/RESULT.json"))
n=sum(json.loads(f.read_text())["n_predictions"] for f in fs)
nv=sum(json.loads(f.read_text())["n_valid"] for f in fs)
print("COMMITTED_GROUPS",len(fs),"/ 6")
print("RECORDED_PREDICTIONS",n,"/ 15900")
print("VALID_PREDICTIONS",nv,"/",n)
f=o/"FINAL/MANIFEST.json"
if f.exists():
    m=json.loads(f.read_text());print(json.dumps({k:v for k,v in m.items() if k!="artifacts"},indent=2))
    print("========== EXACT INTERFACE SUPPORTED ==========")
    for r in csv.DictReader(open(o/"FINAL/INTERFACE_SUMMARY.csv")):
        if r["support"]=="C11_SUPPORTED":
            print(r["model"],r["seed"],"n",r["n"],"delta_cr_P95",r["delta_cr_abs_p95"],"delta_ci_P95",r["delta_ci_abs_p95"],"p_rel_P95",r["p_rel_max_p95"],"q_FD4_rel_P95",r["q_fd4_rel_max_p95"],"canonical_agreement",r["agreement_canonical_rate"])
    print("FINAL_REPORT_AVAILABLE")
else:print("FINAL_REPORT_NOT_YET_AVAILABLE")
PY
