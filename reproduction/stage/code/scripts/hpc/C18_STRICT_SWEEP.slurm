#!/bin/bash
#SBATCH --job-name=C18_STRICT
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-80
#SBATCH --time=20:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C18_STRICT_%A_%a.out
#SBATCH --error=results/logs/C18_STRICT_%A_%a.err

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


# ============================================================
# TASK MAP
#
# 0..32  : A25..A35 × 3 seeds
# 33..80 : B05..B20 × 3 seeds
# ============================================================

if [ "$TASK" -lt 33 ]; then

    BRANCH=A

    LOCAL="$TASK"

    BUDGET_INDEX=$(( LOCAL / 3 ))
    SEED_INDEX=$(( LOCAL % 3 ))

    BUDGET=$(( 25 + BUDGET_INDEX ))

    TRAINER="code/scripts/learning/c18_train_A_strict.py"

else

    BRANCH=B

    LOCAL=$(( TASK - 33 ))

    BUDGET_INDEX=$(( LOCAL / 3 ))
    SEED_INDEX=$(( LOCAL % 3 ))

    BUDGET=$(( 5 + BUDGET_INDEX ))

    TRAINER="code/scripts/learning/c18_train_B_strict.py"

fi


SEED="${SEEDS[$SEED_INDEX]}"

RUN="$(
    printf \
      "%s_N%03d_seed%d_steps10000" \
      "$BRANCH" \
      "$BUDGET" \
      "$SEED"
)"


echo "============================================================"
echo "C18 STRICT ANCHOR SWEEP"
echo "task    = $TASK"
echo "branch  = $BRANCH"
echo "budget  = $BUDGET"
echo "seed    = $SEED"
echo "run     = $RUN"
echo "trainer = $TRAINER"
echo "============================================================"


# ============================================================
# TRAIN FROM SCRATCH
# ============================================================

HELP="$(
    python "$TRAINER" --help 2>&1
)"

CMD=(
    python
    "$TRAINER"
    --budget "$BUDGET"
    --seed "$SEED"
    --steps 10000
)


if printf '%s\n' "$HELP" \
    | grep -q -- '--device'
then
    CMD+=(
        --device cuda
    )
fi


if [ "$BRANCH" = "A" ] \
   && printf '%s\n' "$HELP" \
      | grep -q -- '--core-scale'
then
    CMD+=(
        --core-scale 1.0
    )
fi


echo
echo "TRAIN COMMAND:"
printf ' %q' "${CMD[@]}"
echo
echo


"${CMD[@]}"


CKPT="results/learning/global_pinn/C18_strict_train/${RUN}/checkpoint.pt"


if [ ! -f "$CKPT" ]; then

    echo
    echo "ERROR: expected checkpoint missing:"
    echo "$CKPT"

    exit 1
fi


echo
echo "TRAINING COMPLETE:"
echo "$CKPT"


# ============================================================
# IMMEDIATE FULL-DOMAIN AUDIT
# ============================================================

echo
echo "============================================================"
echo "FULL-DOMAIN AUDIT"
echo "============================================================"


python \
    code/scripts/learning/c18_strict_full_domain_audit.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000


POINTWISE="results/learning/global_pinn/C18_strict_audit/${RUN}/pointwise.csv"


if [ ! -f "$POINTWISE" ]; then

    echo
    echo "ERROR: pointwise audit missing:"
    echo "$POINTWISE"

    exit 1
fi


echo
echo "============================================================"
echo "TASK COMPLETE"
echo "$RUN"
echo "============================================================"
