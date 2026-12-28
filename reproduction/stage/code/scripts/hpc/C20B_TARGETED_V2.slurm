#!/bin/bash
#SBATCH --job-name=C20B_TGT
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --array=0-8
#SBATCH --output=results/logs/C20B_TARGETED_V2_%A_%a.out
#SBATCH --error=results/logs/C20B_TARGETED_V2_%A_%a.err

set -euo pipefail

ROOT="$WORK/Part_III"

cd "$ROOT"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

BUDGETS=(24 28 32)
SEEDS=(12345 23456 34567)

IB=$((SLURM_ARRAY_TASK_ID / 3))
IS=$((SLURM_ARRAY_TASK_ID % 3))

BUDGET="${BUDGETS[$IB]}"
SEED="${SEEDS[$IS]}"
STEPS=10000

printf -v BN "%03d" "$BUDGET"

RUN="B_N${BN}_seed${SEED}_steps${STEPS}"

echo "============================================================"
echo "C20B TARGETED V2"
echo "task=$SLURM_ARRAY_TASK_ID"
echo "run=$RUN"
echo "budget=$BUDGET"
echo "seed=$SEED"
echo "steps=$STEPS"
echo "============================================================"

python \
  code/scripts/learning/c20b_train_cli_v2.py \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --steps "$STEPS"

CKPT="results/learning/global_pinn/C20B_targeted_v2_train/${RUN}/checkpoint.pt"

echo
echo "========== CHECKPOINT =========="

test -s "$CKPT"

ls -lh "$CKPT"

echo
echo "========== FULL DOMAIN AUDIT =========="

python \
  code/scripts/learning/c20b_full_domain_audit_v2.py \
  --branch B \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --steps "$STEPS"

PW="results/learning/global_pinn/C20B_targeted_v2_audit/${RUN}/pointwise.csv"

test -s "$PW"

python - "$PW" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]

df = pd.read_csv(
    path,
    low_memory=False,
)

if len(df) != 5403:
    raise RuntimeError(
        f"Expected 5403 points, got {len(df)}"
    )

print(
    "FULL DOMAIN:",
    len(df),
    "PASS",
)
PY

echo
echo "============================================================"
echo "C20B RUN PASS: $RUN"
echo "============================================================"
