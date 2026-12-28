#!/bin/bash
#SBATCH --job-name=C22B_SMK
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --array=0-1
#SBATCH --output=results/logs/C22B_SMOKE_%A_%a.out
#SBATCH --error=results/logs/C22B_SMOKE_%A_%a.err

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
WCR=${WEIGHTS[$SLURM_ARRAY_TASK_ID]}

printf -v TAG "wcr%02d" "$WCR"

BUDGET=20
SEED=987657
STEPS=1

python code/scripts/learning/c22b_train_cli_v1.py \
  --budget "$BUDGET" \
  --w-cr "$WCR" \
  --seed "$SEED" \
  --steps "$STEPS"

RUN="B_N020_seed987657_steps1"
TRAIN="results/learning/global_pinn/C22B_${TAG}_v1_train"
AUDIT="results/learning/global_pinn/C22B_${TAG}_v1_audit"

test -s "$TRAIN/$RUN/checkpoint.pt"

python \
  "code/scripts/learning/c22b_${TAG}_audit_cli_v1.py" \
  --branch B \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --steps "$STEPS"

python - "$AUDIT/$RUN/pointwise.csv" <<'PY'
import sys
import pandas as pd
x = pd.read_csv(sys.argv[1])
assert len(x) == 5403, len(x)
print("FULL DOMAIN: 5403 PASS")
PY

echo "C22B SMOKE PASS: w_cr=$WCR"
