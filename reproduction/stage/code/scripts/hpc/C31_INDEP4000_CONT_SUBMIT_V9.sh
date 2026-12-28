#!/bin/bash
# Frozen geometry, chained continuation, no values from C11 oracle used.
cd "$WORK/Part_III" || { echo 'Part_III missing' >&2;return 2 2>/dev/null || exit 2; }
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
STAGE="${1:-}"
if [[ "$STAGE" != 'smoke' && "$STAGE" != 'full' ]];then
 echo 'Usage: bash ...CONT_SUBMIT_V9.sh smoke|full' >&2
 return 2 2>/dev/null || exit 2
fi
python -B code/scripts/analysis/c31_indep4000_common_v9.py || { echo 'Geometry preflight failed' >&2;return 2 2>/dev/null || exit 2; }
BASE=results/analysis/C31_independent4000_v9
mkdir -p "$BASE/slurm_logs" "$BASE/slurm_ids"
IDFILE="$BASE/slurm_ids/continuation_${STAGE}.tsv"
if [[ -e "$IDFILE" ]];then echo "Already submitted: $IDFILE" >&2;return 2 2>/dev/null || exit 2;fi
if [[ "$STAGE" == 'smoke' ]];then
 reply=$(sbatch --parsable --array='0-7%3' --export='ALL,C31_CONT_CHUNK=0' \
    code/scripts/hpc/C31_INDEP4000_CONT_TASK_V9.slurm)
 rc=$?
 if (( rc != 0 ));then echo 'Smoke submission failed' >&2;return 1 2>/dev/null || exit 1;fi
 id=${reply%%;*}
 printf 'stage\tchunk\tjob_id\nsmoke\t0\t%s\n' "$id" > "$IDFILE"
 echo "C31V9 classical continuation SMOKE submitted: $id (8 routes x 25 points)"
 exit 0
fi
if [[ "${C31_APPROVE_FULL:-NO}" != 'YES' ]];then
 echo 'Explicit C31_APPROVE_FULL=YES required' >&2;return 2 2>/dev/null || exit 2
fi
python -B - <<'PY' || { echo 'First 25 points of each of 8 routes not complete' >&2;return 2 2>/dev/null || exit 2; }
import sys
sys.path.insert(0,'code/scripts/analysis')
from pathlib import Path
from c31_indep4000_common_v9 import check_sample,check_routes,BASE
pts,m=check_sample();routes=check_routes(pts,m)
for rid in range(8):
 for row in routes[(routes.route_id==rid)&(routes.step<25)].itertuples(index=False):
  br=str(row.branch);sid=int(row.sample_id)
  p=BASE/'continuation/pointwise'/f'C31V9_CONT_{sid:04d}_{br}.json'
  if not p.is_file():raise RuntimeError(str(p))
print('CONTINUATION SMOKE GATE PASS')
PY
printf 'stage\tchunk\tjob_id\n' > "$IDFILE"
previous=''
for chunk in $(seq 1 19);do
 dep=()
 if [[ -n "$previous" ]];then dep=("--dependency=afterok:$previous");fi
 reply=$(sbatch --parsable "${dep[@]}" --array='0-7%3' \
    --export="ALL,C31_CONT_CHUNK=$chunk" \
    code/scripts/hpc/C31_INDEP4000_CONT_TASK_V9.slurm)
 rc=$?
 if (( rc != 0 ));then echo "PARTIAL SUBMISSION: see $IDFILE" >&2;return 1 2>/dev/null || exit 1;fi
 id=${reply%%;*}
 printf 'full\t%s\t%s\n' "$chunk" "$id" >> "$IDFILE"
 previous="$id"
done
echo "C31V9 continuation submitted 19 remaining 8-route stages, max 3 routes in parallel; IDs: $IDFILE"
