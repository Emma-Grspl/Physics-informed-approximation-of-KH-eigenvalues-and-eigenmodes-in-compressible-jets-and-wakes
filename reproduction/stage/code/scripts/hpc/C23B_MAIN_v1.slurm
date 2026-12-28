#!/bin/bash
#SBATCH --job-name=C23B_NEG
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --array=0-11%12
#SBATCH --output=results/logs/C23B_NEG_%A_%a.out
#SBATCH --error=results/logs/C23B_NEG_%A_%a.err

set -euo pipefail
cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

CR=(3 6)
NEG=(100 1000)
SEEDS=(12345 23456 34567)

WCR=${CR[$((SLURM_ARRAY_TASK_ID / 6))]}
WNEG=${NEG[$(((SLURM_ARRAY_TASK_ID % 6) / 3))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}

printf -v NAME "wcr%02d_wneg%04d" "$WCR" "$WNEG"

RUN="B_N028_seed${SEED}_steps10000"

TRAIN="results/learning/global_pinn/C23B_${NAME}_v1_train"
AUDIT="results/learning/global_pinn/C23B_${NAME}_v1_audit"

echo "C23B: $NAME, seed=$SEED"

python code/scripts/learning/c23b_train_cli_v1.py \
  --w-cr "$WCR" \
  --w-neg "$WNEG" \
  --seed "$SEED" \
  --steps 10000

test -s "$TRAIN/$RUN/checkpoint.pt"

python \
  "code/scripts/learning/c23b_${NAME}_audit_cli_v1.py" \
  --branch B \
  --budget 28 \
  --seed "$SEED" \
  --steps 10000

python - "$AUDIT/$RUN/pointwise.csv" <<'PY'
import sys
import pandas as pd

x = pd.read_csv(sys.argv[1])

assert len(x) == 5403
assert x.global_index.is_unique

print("FULL DOMAIN: 5403 PASS")
PY

echo "C23B RUN PASS: $NAME seed=$SEED"
