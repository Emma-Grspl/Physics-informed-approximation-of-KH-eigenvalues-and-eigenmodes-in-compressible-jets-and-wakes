#!/usr/bin/env bash
set -euo pipefail
cd "${WORK:?Missing WORK}/Part_III"
BASE="results/analysis/C31_V31_FINAL_INDEPENDENT_V1"
RUNNER="code/scripts/analysis/c31_v31_classical_candidates_v2.py"
python -B "$RUNNER" --audit
if [[ ! -f "$BASE/CLASSICAL_PILOT_V2_JOBID.txt" ]]; then
  echo 'STOP: no V2 pilot job ID'; exit 2
fi
if [[ -f "$BASE/CLASSICAL_RAW_V2_JOBID.txt" ]]; then
  echo 'STOP: V2 raw already submitted'; exit 2
fi
PILOT=$(cat "$BASE/CLASSICAL_PILOT_V2_JOBID.txt")
if [[ ! "$PILOT" =~ ^[0-9]+$ ]]; then echo 'STOP: bad pilot ID'; exit 2; fi
# Look at accounting, require two jobs completed with success.
SACCT=$(sacct -X -n -P -j "$PILOT" --format=JobID,State,ExitCode)
for TASK in 0 1; do
  if ! printf '%s\n' "$SACCT" | awk -F'|' -v jid="${PILOT}_${TASK}" '$1==jid && $2=="COMPLETED" && $3=="0:0" {ok=1} END {exit !ok}'; then
    echo "STOP: pilot ${PILOT}_${TASK} not COMPLETED 0:0" >&2; exit 2
  fi
done
python -B "$RUNNER" --status
python -B - <<'PY_CHECK'
from pathlib import Path
import json,hashlib
b=Path('results/analysis/C31_V31_FINAL_INDEPENDENT_V1/CLASSICAL_PILOT_V2')
for chunk, sid in ((0,0),(100,2000)):
    j=b/f'chunk_{chunk:03d}.json';z=j.with_suffix('.npz')
    if not j.is_file() or not z.is_file():raise SystemExit('STOP: missing pilot pair')
    d=json.loads(j.read_text())
    if d['n_total']!=1 or d['n_candidates']!=1 or len(d['pointwise'])!=1:raise SystemExit('STOP: failed QC pilot')
    if d['pointwise'][0]['status']!='CLASSICAL_CANDIDATE_QC_PASS' or d['pointwise'][0]['sample_id']!=sid:raise SystemExit('STOP: unexpected pilot point/status')
    if hashlib.sha256(z.read_bytes()).hexdigest()!=d['npz_sha256']:raise SystemExit('STOP: altered pilot NPZ')
print('V31 V2 PILOT PAIR SCIENTIFIC+SERIALIZATION GATE PASS')
PY_CHECK
if [[ -d "$BASE/CLASSICAL_RAW_V2" ]] && find "$BASE/CLASSICAL_RAW_V2" -type f | grep -q .; then
  echo 'STOP: raw data already exists' >&2; exit 2
fi
RAW=$(sbatch --parsable code/scripts/hpc/C31_V31_CLASSICAL_RAW_V2.slurm)
printf '%s\n' "$RAW" > "$BASE/CLASSICAL_RAW_V2_JOBID.txt"
echo "V31 CLASSICAL RAW V2 SUBMITTED: $RAW (200 tasks, 4000 candidates; still provisional)"
