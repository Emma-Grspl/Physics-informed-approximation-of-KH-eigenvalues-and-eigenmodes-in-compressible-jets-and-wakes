#!/bin/bash
#SBATCH --job-name=C34_B_EVAL
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00

set -euo pipefail

N="${1:?Missing anchor budget}"

module purge
module load pytorch-gpu/py3/2.1.1

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

unset PYTHONPATH

cd "$WORK/Part_III"

NAME="C34_B_DENSIFIED_ATLAS_V1"

OUT="results/learning/global_pinn/$NAME"

RES="results/analysis/$NAME"

LOG="results/analysis/${NAME}_LOGS"

TAG=$(printf 'C2_N%03d_seed34567' "$N")

sha256sum -c --quiet "$LOG/SOURCES.sha256"

python -u -B \
    code/scripts/learning/c34_b_densified_atlas_v1.py \
    --mode eval \
    --atlas C2 \
    --N "$N" \
    --train-dir "$OUT/$TAG" \
    --out "$RES/$TAG"

