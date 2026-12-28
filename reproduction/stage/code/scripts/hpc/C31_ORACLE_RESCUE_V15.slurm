#!/bin/bash
#SBATCH --job-name=C31R15
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --open-mode=append

cd "$WORK/Part_III" || exit 2
module load pytorch-gpu/py3/2.1.1 || exit 2
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${C31_V15_MANIFEST:?Missing C31_V15_MANIFEST}"
read -r SID PHASE EXTRA < <(python -B - "$C31_V15_MANIFEST" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
i=int(sys.argv[2]); ids=p['ids']
if i<0 or i>=len(ids):raise SystemExit('Invalid manifest task index')
print(ids[i],p['phase'],p['extra'])
PY
)
if [ -z "$SID" ]; then echo "Unable to read manifest" >&2; exit 2; fi
python -B code/scripts/analysis/c31_oracle_rescue_v15.py \
  --run "$SID" --phase "$PHASE" --extra "$EXTRA"
