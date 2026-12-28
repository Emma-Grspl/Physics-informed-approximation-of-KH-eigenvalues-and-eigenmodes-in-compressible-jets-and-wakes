#!/bin/bash
#SBATCH --job-name=C24A2_SMK
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/C24A2_SMOKE_%j.out
#SBATCH --error=results/logs/C24A2_SMOKE_%j.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SEED=987660
STEPS=1

python code/scripts/learning/c24a_train_cli_v1.py \
  --seed "$SEED" \
  --steps "$STEPS"

RUN="B_N028_seed${SEED}_steps${STEPS}"
TAG="C24A_B28_spbeta10_v1"

TRAIN="results/learning/global_pinn/${TAG}_train"
AUDIT="results/learning/global_pinn/${TAG}_audit"

test -s "$TRAIN/$RUN/checkpoint.pt"

python code/scripts/learning/c24a_audit_cli_v2.py \
  --branch B \
  --budget 28 \
  --seed "$SEED" \
  --steps "$STEPS"

python - "$AUDIT/$RUN/pointwise.csv" <<'PY'
import sys
import numpy as np
import pandas as pd

x = pd.read_csv(sys.argv[1])

assert len(x) == 5403
assert x.global_index.is_unique
assert np.isfinite(x.ci_pred).all()

minimum = float(x.ci_pred.min())
n_negative = int((x.ci_pred <= 0).sum())

print("ci_min =", minimum)
print("nonpositive_ci =", n_negative)

assert minimum > 0
assert n_negative == 0

print("C24A POSITIVITY SMOKE: PASS")
PY

echo "C24A SMOKE PASS"
