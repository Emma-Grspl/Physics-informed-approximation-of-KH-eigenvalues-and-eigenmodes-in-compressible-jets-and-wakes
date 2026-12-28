#!/bin/bash
#SBATCH --job-name=C33_A_EVAL
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00

set -euo pipefail

N="${1:?}"
SEED="${2:?}"

module purge
module load pytorch-gpu/py3/2.1.1

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

unset PYTHONPATH

cd "$WORK/Part_III"

NAME="C33_A_STRICT_CURRICULUM_V2"

LOG="results/analysis/${NAME}_LOGS"

OUT="results/learning/global_pinn/$NAME"

RES="results/analysis/$NAME"

TAG=$(printf 'N%03d_seed%s' "$N" "$SEED")

sha256sum -c --quiet "$LOG/SOURCES.sha256"

python -u -B \
    code/scripts/learning/c33_a_strict_curriculum_v2_fine2.py \
    --mode eval \
    --N "$N" \
    --seed "$SEED" \
    --train-dir "$OUT/$TAG" \
    --out "$RES/$TAG"

