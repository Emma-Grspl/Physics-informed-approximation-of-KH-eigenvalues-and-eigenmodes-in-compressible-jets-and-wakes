#!/bin/bash
#SBATCH --job-name=C25B_SMK
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/C25B_SMOKE_%j.out
#SBATCH --error=results/logs/C25B_SMOKE_%j.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SEED=987672
STEPS=1
TAG="C25B_B34_ciweight100_v1"
RUN="B_N034_seed${SEED}_steps${STEPS}"

python code/scripts/learning/c25b_train_cli_v1.py \
    --seed "$SEED" \
    --steps "$STEPS"

CKPT="results/learning/global_pinn/${TAG}_train/${RUN}/checkpoint.pt"

test -s "$CKPT"

python code/scripts/learning/c25b_audit_cli_v1.py \
    --branch B \
    --budget 34 \
    --seed "$SEED" \
    --steps "$STEPS"

CSV="results/learning/global_pinn/${TAG}_audit/${RUN}/pointwise.csv"

python - "$CSV" <<'PY'
from pathlib import Path
import sys
import numpy as np
import pandas as pd

p = Path(sys.argv[1])
assert p.is_file()

x = pd.read_csv(p)

assert len(x) == 5403
assert x.global_index.is_unique

cols = [
    "cr_pred", "ci_pred",
    "p_rel_l2", "overlap"
]

assert np.isfinite(x[cols].to_numpy()).all()

print("C24B SMOKE AUDIT 5403: PASS")
PY

echo "C24B SMOKE PASS"
