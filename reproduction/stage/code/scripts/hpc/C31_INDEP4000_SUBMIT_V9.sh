#!/bin/bash
# Guarded, idempotent stage submitter. No interactive 'set -e'.
cd "$WORK/Part_III" || { echo 'Cannot find Part_III' >&2; return 2 2>/dev/null || exit 2; }
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
BASE=results/analysis/C31_independent4000_v9
KIND="${1:-}"
STAGE="${2:-}"
if [[ "$KIND" != "oracle" && "$KIND" != "benchmark" && "$KIND" != "score" ]]; then
  echo 'Usage: bash ...SUBMIT_V9.sh oracle|benchmark|score smoke|full' >&2
  return 2 2>/dev/null || exit 2
fi
if [[ "$STAGE" != "smoke" && "$STAGE" != "full" ]]; then
  echo 'Stage must be smoke or full' >&2
  return 2 2>/dev/null || exit 2
fi
python -B code/scripts/analysis/c31_indep4000_common_v9.py || { echo 'Preflight failed; no submit' >&2; return 2 2>/dev/null || exit 2; }
mkdir -p "$BASE/slurm_logs" "$BASE/slurm_ids"
IDFILE="$BASE/slurm_ids/${KIND}_${STAGE}.tsv"
if [[ -e "$IDFILE" ]]; then
  echo "Existing $IDFILE; refusing duplicate." >&2
  return 2 2>/dev/null || exit 2
fi
if [[ "$STAGE" == 'smoke' ]]; then
  # Validate branch + each domain stratum before full-scale launch.
  case "$KIND" in oracle) K=smoke_oracle;;benchmark) K=smoke_benchmark;;score) K=smoke_score;;esac
  if [[ "$KIND" == 'score' ]]; then
    # Score the same eight samples after all continuation output exists.
    python -B - <<'PY_GATE_SCORE' || { echo 'Missing outputs for score smoke' >&2;return 2 2>/dev/null || exit 2; }
from pathlib import Path
b=Path('results/analysis/C31_independent4000_v9')
for idx in (0,500,1000,1500,2000,2500,3000,3500):
 br='A' if idx<2000 else 'B'
 for p in (b/'oracle/pointwise'/f'C31V9_REF_{idx:04d}_{br}.json',
           b/'benchmark/pointwise'/f'C31V9_{idx:04d}_{br}.json',
           b/'continuation/pointwise'/f'C31V9_CONT_{idx:04d}_{br}.json'):
  if not p.is_file():raise RuntimeError('Missing '+str(p))
print('Score smoke ready')
PY_GATE_SCORE
  fi
  reply=$(sbatch --parsable --array='0-7%2' --job-name="C31V9_${KIND:0:1}S" \
      --export="ALL,C31_JOB_KIND=$K,C31_OFFSET=0" \
      code/scripts/hpc/C31_INDEP4000_TASK_V9.slurm)
  rc=$?
  if (( rc != 0 ));then echo 'Smoke sbatch failed' >&2;return 1 2>/dev/null || exit 1;fi
  id=${reply%%;*}
  if [[ ! "$id" =~ ^[0-9]+$ ]];then echo "Unknown submit response: $reply" >&2;return 1 2>/dev/null || exit 1;fi
  printf 'kind\tstage\toffset\tjob_id\n%s\tsmoke\t0\t%s\n' "$KIND" "$id" > "$IDFILE"
  echo "SUBMITTED $KIND SMOKE job $id; 8 points, at most 2 concurrent"
  exit 0
fi
if [[ "${C31_APPROVE_FULL:-NO}" != 'YES' ]];then
  echo 'STOP: full scale requires explicit C31_APPROVE_FULL=YES in this invocation' >&2
  return 2 2>/dev/null || exit 2
fi
# Both independent oracle and benchmark smoke must already have produced files.
python -B - <<'PY' || { echo 'Smoke results incomplete; full submission prohibited' >&2;return 2 2>/dev/null || exit 2; }
from pathlib import Path
import json
b=Path('results/analysis/C31_independent4000_v9')
for idx in [0,500,1000,1500,2000,2500,3000,3500]:
    br='A' if idx<2000 else 'B'
    q=b/'oracle/pointwise'/f'C31V9_REF_{idx:04d}_{br}.json'
    r=b/'benchmark/pointwise'/f'C31V9_{idx:04d}_{br}.json'
    if not q.is_file() or not r.is_file():raise RuntimeError(f'Missing smoke {idx}')
    z=json.loads(q.read_text());t=json.loads(r.read_text())
    if z['status']!='REPEATED_NUMERICALLY_VERIFIED':
        raise RuntimeError(f'Oracle smoke {idx}: {z["status"]}; inspect first')
    if t['status']!='C31V9_BENCHMARK_UNSCORED':
        raise RuntimeError(f'Bad benchmark smoke {idx}')
print('V9 SMOKE GATE PASS: eight external oracle and benchmark reports')
PY
if [[ "$KIND" == 'score' ]];then
  python -B - <<'PY_SCORE_READY' || { echo 'Full scoring refused: incomplete inputs' >&2;return 2 2>/dev/null || exit 2; }
from pathlib import Path
base=Path('results/analysis/C31_independent4000_v9')
for sub,prefix in (('oracle/pointwise','C31V9_REF_'),('benchmark/pointwise','C31V9_'),('continuation/pointwise','C31V9_CONT_')):
 d=base/sub
 n=len(list(d.glob(prefix+'*.json'))) if d.is_dir() else 0
 if n!=4000:raise RuntimeError(f'{sub}: {n}/4000 expected reports')
print('V9 inputs ready for offline scoring')
PY_SCORE_READY
fi
# Full run schedules 20 chunks of 200 samples each, ordered sequentially to
# cap globally at max 3 simultaneous tasks PER kind, without oversized arrays.
# If a chunk fails, afterok keeps following chunks blocked instead of continuing.
printf 'kind\tstage\toffset\tjob_id\n' > "$IDFILE"
prev=''
for offset in $(seq 0 200 3800);do
  # Avoid overwriting the 8 sample-specific smoke reports.
  arr='0-199%3'
  case "$offset" in
    0) arr='1-199%3';;
    400|1000|1400|2400|3000|3400) :;;
  esac
  # Exclude smoke IDs {0,500,1000,1500,2000,2500,3000,3500}.
  # For nonzero offsets divisible by 500, exclude their matching local ID.
  # Slurm accepts comma-separated intervals; interval builder below is robust.
  arr=$(C31_OFFSET="$offset" python - <<'PY'
import os
v=int(os.environ['C31_OFFSET'])
ids=[i for i in range(200) if v+i not in (0,500,1000,1500,2000,2500,3000,3500)]
# Max 200 entries accepted; use compressed integer range expression.
groups=[];start=prev=ids[0]
for x in ids[1:]:
 if x!=prev+1:
  groups.append(str(start) if start==prev else f'{start}-{prev}');start=x
 prev=x
groups.append(str(start) if start==prev else f'{start}-{prev}')
print(','.join(groups)+'%3')
PY
) || { echo 'Array offset computation failed' >&2;return 2 2>/dev/null || exit 2; }
  dependency=()
  if [[ -n "$prev" ]];then dependency=("--dependency=afterok:$prev");fi
  reply=$(sbatch --parsable "${dependency[@]}" --array="$arr" --job-name="C31V9_${KIND:0:1}" \
     --export="ALL,C31_JOB_KIND=$KIND,C31_OFFSET=$offset" \
     code/scripts/hpc/C31_INDEP4000_TASK_V9.slurm)
  rc=$?
  if (( rc != 0 ));then
    echo "SUBMISSION PARTIAL: prior ids are in $IDFILE; stop without duplicate" >&2
    return 1 2>/dev/null || exit 1
  fi
  id=${reply%%;*}
  if [[ ! "$id" =~ ^[0-9]+$ ]];then echo "Unrecognized Slurm response $reply" >&2;return 1 2>/dev/null || exit 1;fi
  printf '%s\tfull\t%s\t%s\n' "$KIND" "$offset" "$id" >> "$IDFILE"
  prev="$id"
done
echo "SUBMITTED 20 chained chunks of $KIND (excluding smoke IDs); max 3 concurrent $KIND tasks"
echo "Job IDs: $IDFILE"
