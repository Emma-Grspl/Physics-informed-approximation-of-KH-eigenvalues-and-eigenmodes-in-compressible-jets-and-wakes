#!/bin/bash
# Submit C31 V20 2-branch CPU-only inference + dependent offline scoring.
cd "${WORK:?Missing WORK}/Part_III" || { echo 'STOP: cannot enter Part_III'; exit 2; }
BASE='results/analysis/C31_V20_PINN_DIRECT_2000_AB_V1'
SUB="$BASE/submission_v20.json"
if [ -e "$SUB" ]; then
    echo "STOP: already submitted: $SUB"; exit 2
fi
if [ -e "$BASE/A" ] || [ -e "$BASE/B" ] || [ -e "$BASE/scores" ]; then
    echo 'STOP: existing V20 results; refusing duplicate job'; exit 2
fi
if ! python -B code/scripts/analysis/c31_pinn_direct_v20.py --preflight; then
    echo 'STOP: V20 preflight failed'; exit 2
fi
mkdir -p "$BASE/logs" || exit 2
JOB=$(sbatch --parsable --array=0-1%2 --output="$PWD/$BASE/logs/pinn_%A_%a.out" --error="$PWD/$BASE/logs/pinn_%A_%a.err" code/scripts/hpc/C31_PINN_DIRECT_V20_JZFIX_V1.slurm)
RC=$?
if [ "$RC" -ne 0 ]; then
    echo "STOP: sbatch PINN failed $JOB"; exit 2
fi
JOB=${JOB%%;*}
if ! [[ "$JOB" =~ ^[0-9]+$ ]]; then
    echo "STOP: unexpected PINN job ID: $JOB"; exit 2
fi
echo "SUBMITTED PINN ARRAY $JOB (A=0, B=1; max_parallel=2)"
SCORE=$(sbatch --parsable --dependency="afterok:$JOB" --output="$PWD/$BASE/logs/score_%j.out" --error="$PWD/$BASE/logs/score_%j.err" code/scripts/hpc/C31_PINN_SCORE_V20_JZFIX_V1.slurm)
RC=$?
if [ "$RC" -ne 0 ]; then
    echo "WARNING: score job submission failed; inference job $JOB is running."
    echo "Run offline scoring manually after completion: python -B code/scripts/analysis/c31_pinn_direct_v20.py --score"
    SCORE=''
else
    SCORE=${SCORE%%;*}
    echo "SUBMITTED OFFLINE SCORING $SCORE dependent afterok:$JOB"
fi
python -B - "$SUB" "$JOB" "$SCORE" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); data={
    'campaign':'C31_V20_PINN_DIRECT_2000_AB_V1',
    'array_jobid':sys.argv[2], 'scoring_jobid':sys.argv[3] or None,
    'array_map':{'0':'A','1':'B'},'n_repetitions_per_point':50,
    'policy':'CPU float64 one thread, reference-blind timing; separate offline scoring',
}
with p.open('x') as f:json.dump(data,f,indent=2);f.write('\n')
print('SUBMISSION_MANIFEST',p.resolve())
PY
