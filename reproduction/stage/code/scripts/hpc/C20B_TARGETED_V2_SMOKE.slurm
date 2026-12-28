#!/bin/bash
#SBATCH --job-name=C20B_SMK
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/C20B_SMOKE_%j.out
#SBATCH --error=results/logs/C20B_SMOKE_%j.err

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

BUDGET=24
SEED=987656
STEPS=1

echo "============================================================"
echo "C20B TARGETED V2 SMOKE"
echo "budget=$BUDGET"
echo "seed=$SEED"
echo "steps=$STEPS"
echo "============================================================"

python \
  code/scripts/learning/c20b_train_cli_v2.py \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --steps "$STEPS"

RUN="B_N024_seed987656_steps1"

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
        f"Expected 5403 full-domain points, got {len(df)}"
    )

print(
    "FULL DOMAIN:",
    len(df),
    "PASS",
)
PY

echo
echo "============================================================"
echo "C20B SMOKE PASS"
echo "============================================================"
