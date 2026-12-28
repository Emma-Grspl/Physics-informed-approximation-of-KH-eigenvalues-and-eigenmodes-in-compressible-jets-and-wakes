#!/bin/bash
#SBATCH --job-name=C24A2_SP
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --array=0-2%3
#SBATCH --output=results/logs/C24A2_SP_%A_%a.out
#SBATCH --error=results/logs/C24A2_SP_%A_%a.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SEEDS=(12345 23456 34567)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

STEPS=10000
TAG="C24A_B28_spbeta10_v1"

RUN="B_N028_seed${SEED}_steps${STEPS}"
TRAIN="results/learning/global_pinn/${TAG}_train"
AUDIT="results/learning/global_pinn/${TAG}_audit"

echo "C24A B28 Softplus beta=10 seed=$SEED"

python code/scripts/learning/c24a_train_cli_v1.py \
  --seed "$SEED" \
  --steps "$STEPS"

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

cols = [
    "cr_ref", "ci_ref", "cr_pred", "ci_pred",
    "p_rel_l2", "overlap"
]

assert np.isfinite(x[cols].to_numpy()).all()

minimum = float(x.ci_pred.min())
assert minimum > 0, minimum

print("FULL DOMAIN: 5403 PASS")
print("STRICT POSITIVITY: PASS")
print("MINIMUM ci =", minimum)
PY

echo "C24A RUN PASS: seed=$SEED"
