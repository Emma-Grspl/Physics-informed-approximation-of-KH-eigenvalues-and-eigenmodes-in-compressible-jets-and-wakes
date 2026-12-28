#!/bin/bash
#SBATCH --job-name=C18_STR_V2
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-80
#SBATCH --time=20:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C18_STRICT_V2_%A_%a.out
#SBATCH --error=results/logs/C18_STRICT_V2_%A_%a.err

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


SEEDS=(
    12345
    23456
    34567
)


TASK="$SLURM_ARRAY_TASK_ID"


# 0..32  = A25..A35, 3 seeds each
# 33..80 = B05..B20, 3 seeds each

if [ "$TASK" -lt 33 ]; then

    BRANCH=A

    LOCAL="$TASK"

    BUDGET=$(( 25 + LOCAL / 3 ))
    SEED_INDEX=$(( LOCAL % 3 ))

else

    BRANCH=B

    LOCAL=$(( TASK - 33 ))

    BUDGET=$(( 5 + LOCAL / 3 ))
    SEED_INDEX=$(( LOCAL % 3 ))

fi


SEED="${SEEDS[$SEED_INDEX]}"
STEPS=10000


RUN="$(
    printf \
      "%s_N%03d_seed%d_steps%d" \
      "$BRANCH" \
      "$BUDGET" \
      "$SEED" \
      "$STEPS"
)"


echo "============================================================"
echo "C18 STRICT V2"
echo "task   = $TASK"
echo "branch = $BRANCH"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "run    = $RUN"
echo "============================================================"


python \
    code/scripts/learning/c18_train_cli_v2.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


CKPT="results/learning/global_pinn/C18_strict_train/${RUN}/checkpoint.pt"


if [ ! -f "$CKPT" ]; then

    echo "ERROR: training finished but checkpoint absent:"
    echo "$CKPT"

    exit 1
fi


python \
    code/scripts/learning/c18_audit_cli_v2.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


POINTWISE="results/learning/global_pinn/C18_strict_audit/${RUN}/pointwise.csv"


if [ ! -f "$POINTWISE" ]; then

    echo "ERROR: audit did not create pointwise.csv:"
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
        f"{branch}: expected {expected}, "
        f"got {len(df)}"
    )

print(
    f"FULL DOMAIN AUDIT PASS: "
    f"{branch} n={len(df)}"
)
PY


echo
echo "============================================================"
echo "TASK COMPLETE"
echo "$RUN"
echo "============================================================"
