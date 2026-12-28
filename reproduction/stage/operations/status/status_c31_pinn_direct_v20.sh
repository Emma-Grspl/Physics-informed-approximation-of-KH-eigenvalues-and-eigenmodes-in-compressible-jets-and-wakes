#!/bin/bash
cd "${WORK:?Missing WORK}/Part_III" || exit 2
BASE='results/analysis/C31_V20_PINN_DIRECT_2000_AB_V1'
SUB="$BASE/submission_v20.json"
if [ ! -f "$SUB" ]; then
    echo "NO SUBMISSION YET: $SUB"
    exit 0
fi
read -r ARRAY SCORE < <(python -B - "$SUB" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]));print(m['array_jobid'],m.get('scoring_jobid') or '')
PY
)
echo "========== V20 JOBS PINN=$ARRAY SCORING=${SCORE:-not_submitted} =========="
echo '========== SQUEUE =========='
squeue -j "$ARRAY${SCORE:+,$SCORE}" -o '%.20i %.20j %.12T %.12M %.6D' 2>/dev/null || true
echo '========== SACCT =========='
if [ -n "$SCORE" ]; then
  sacct -X -j "$ARRAY,$SCORE" --format=JobID,JobName,State%22,ExitCode,Elapsed 2>/dev/null || true
else
  sacct -X -j "$ARRAY" --format=JobID,JobName,State%22,ExitCode,Elapsed 2>/dev/null || true
fi
echo '========== INFERENCE / SCORING =========='
python -B code/scripts/analysis/c31_pinn_direct_v20.py --status
echo '========== RECENT PROGRESS =========='
for f in "$BASE"/logs/pinn_*.out "$BASE"/logs/score_*.out; do
    [ -f "$f" ] || continue
    echo "--- $f"; tail -n 4 "$f"
done
echo '========== NONEMPTY ERR LOGS =========='
for f in "$BASE"/logs/*.err; do
    [ -s "$f" ] || continue
    echo "--- $f"; tail -n 15 "$f"
done
