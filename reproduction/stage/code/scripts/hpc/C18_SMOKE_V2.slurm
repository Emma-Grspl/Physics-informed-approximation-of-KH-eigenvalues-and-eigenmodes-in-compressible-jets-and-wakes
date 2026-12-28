#!/bin/bash
#SBATCH --job-name=C18_SMOKE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C18_SMOKE_V2_%A_%a.out
#SBATCH --error=results/logs/C18_SMOKE_V2_%A_%a.err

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

else

    BRANCH=B
    BUDGET=20

fi


SEED=987654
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
echo "C18 SMOKE V2"
echo "branch = $BRANCH"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "steps  = $STEPS"
echo "============================================================"


python \
    code/scripts/learning/c18_train_cli_v2.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


CKPT="results/learning/global_pinn/C18_strict_train/${RUN}/checkpoint.pt"


if [ ! -f "$CKPT" ]; then

    echo "ERROR: checkpoint not produced:"
    echo "$CKPT"

    exit 1
fi


echo
echo "CHECKPOINT PASS:"
echo "$CKPT"


python \
    code/scripts/learning/c18_audit_cli_v2.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


POINTWISE="results/learning/global_pinn/C18_strict_audit/${RUN}/pointwise.csv"


if [ ! -f "$POINTWISE" ]; then

    echo "ERROR: full-domain pointwise audit absent:"
    echo "$POINTWISE"

    exit 1
fi


python - \
    "$POINTWISE" \
    "$BRANCH" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
branch = sys.argv[2]

df = pd.read_csv(
    path,
    low_memory=False,
)

expected = (
    3809
    if branch == "A"
    else 5403
)

if len(df) != expected:
    raise RuntimeError(
        f"{branch}: expected full-domain "
        f"n={expected}, got {len(df)}"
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
        f"missing pointwise columns: "
        f"{sorted(missing)}"
    )

print(
    f"SMOKE {branch}: "
    f"full-domain n={len(df)} PASS"
)
PY


echo
echo "============================================================"
echo "C18 SMOKE V2 PASS"
echo "============================================================"
