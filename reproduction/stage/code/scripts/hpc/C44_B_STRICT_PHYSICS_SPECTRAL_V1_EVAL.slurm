#!/bin/bash
#SBATCH --job-name=C44_B_EVAL
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:45:00
set -euo pipefail
N="${1:?}"; SEED="${2:?}"
module purge
module load pytorch-gpu/py3/2.1.1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
cd "$WORK/Part_III"
NAME=C44_B_STRICT_PHYSICS_SPECTRAL_V1
TAG=$(printf 'N%03d_seed%s' "$N" "$SEED")
sha256sum -c --quiet "results/analysis/${NAME}_LOGS/SOURCES.sha256"
python -u -B code/scripts/learning/c44_b_strict_physics_spectral_v1.py --mode eval --N "$N" --seed "$SEED" --train-dir "results/learning/global_pinn/$NAME/$TAG" --out "results/analysis/$NAME/$TAG"
