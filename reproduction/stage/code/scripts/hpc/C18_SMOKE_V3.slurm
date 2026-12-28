#!/bin/bash
#SBATCH --job-name=C18_SMK_V3
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C18_SMOKE_V3_%A_%a.out
#SBATCH --error=results/logs/C18_SMOKE_V3_%A_%a.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

export PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1


if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    BRANCH=A
    BUDGET=35
    EXPECTED=3809
else
    BRANCH=B
    BUDGET=20
    EXPECTED=5403
fi


SEED=987655
STEPS=1

RUN="$(
    printf \
      "%s_N%03d_seed%d_steps%d" \
      "$BRANCH" \
      "$BUDGET" \
      "$SEED" \
      "$STEPS"
)"


echo "============================================================"
echo "C18 SMOKE V3"
echo "branch=$BRANCH"
echo "budget=$BUDGET"
echo "seed=$SEED"
echo "============================================================"


python \
    code/scripts/learning/c18_train_cli_v3.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


CKPT="results/learning/global_pinn/C18_checkpoint_stage/${RUN}/checkpoint.pt"

test -f "$CKPT"


echo
echo "STAGED CHECKPOINT:"
readlink -f "$CKPT"


python \
    code/scripts/learning/c18_full_domain_audit_v3.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


POINTWISE="results/learning/global_pinn/C18_strict_audit_v3/${RUN}/pointwise.csv"

test -f "$POINTWISE"


python - \
    "$POINTWISE" \
    "$EXPECTED" <<'PY'
import sys
import pandas as pd

p = sys.argv[1]
expected = int(
    sys.argv[2]
)

df = pd.read_csv(
    p,
    low_memory=False,
)

if len(df) != expected:
    raise RuntimeError(
        f"expected {expected}, "
        f"got {len(df)}"
    )

required = {
    "cr_ref",
    "ci_ref",
    "cr_pred",
    "ci_pred",
    "p_rel_l2",
    "overlap",
}

missing = (
    required
    - set(df.columns)
)

if missing:
    raise RuntimeError(
        f"missing columns: "
        f"{sorted(missing)}"
    )

print(
    "FULL-DOMAIN AUDIT:",
    len(df),
    "PASS",
)
PY


echo
echo "============================================================"
echo "C18 SMOKE V3 PASS"
echo "============================================================"
