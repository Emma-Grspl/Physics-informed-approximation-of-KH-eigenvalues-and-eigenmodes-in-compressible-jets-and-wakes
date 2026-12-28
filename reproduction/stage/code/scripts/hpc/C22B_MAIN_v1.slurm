#!/bin/bash
#SBATCH --job-name=C22B_WCR
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --array=0-11%12
#SBATCH --output=results/logs/C22B_WCR_%A_%a.out
#SBATCH --error=results/logs/C22B_WCR_%A_%a.err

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

WEIGHTS=(3 6)
BUDGETS=(20 28)
SEEDS=(12345 23456 34567)

IW=$((SLURM_ARRAY_TASK_ID / 6))
IB=$(((SLURM_ARRAY_TASK_ID % 6) / 3))
IS=$((SLURM_ARRAY_TASK_ID % 3))

WCR="${WEIGHTS[$IW]}"
BUDGET="${BUDGETS[$IB]}"
SEED="${SEEDS[$IS]}"
STEPS=10000

printf -v TAG "wcr%02d" "$WCR"
printf -v BN "%03d" "$BUDGET"

RUN="B_N${BN}_seed${SEED}_steps${STEPS}"
TRAIN="results/learning/global_pinn/C22B_${TAG}_v1_train"
AUDIT="results/learning/global_pinn/C22B_${TAG}_v1_audit"

echo "=================================================="
echo "C22B TRAINING $RUN w_cr=$WCR"
echo "task=$SLURM_ARRAY_TASK_ID"
echo "=================================================="

python code/scripts/learning/c22b_train_cli_v1.py \
  --budget "$BUDGET" \
  --w-cr "$WCR" \
  --seed "$SEED" \
  --steps "$STEPS"

test -s "$TRAIN/$RUN/checkpoint.pt"

echo "========== FULL-DOMAIN MODAL AUDIT =========="

python \
  "code/scripts/learning/c22b_${TAG}_audit_cli_v1.py" \
  --branch B \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --steps "$STEPS"

python - "$AUDIT/$RUN/pointwise.csv" <<'PY'
import sys
import pandas as pd

p = sys.argv[1]
x = pd.read_csv(p, low_memory=False)

assert len(x) == 5403, (p, len(x))
assert x.global_index.is_unique

print("FULL-DOMAIN AUDIT: 5403 PASS")
PY

echo "C22B RUN PASS: $RUN w_cr=$WCR"
