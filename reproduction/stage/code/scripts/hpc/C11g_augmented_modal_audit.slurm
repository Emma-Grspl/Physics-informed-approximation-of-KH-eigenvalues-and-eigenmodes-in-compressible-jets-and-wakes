#!/bin/bash
#SBATCH --job-name=C11G_AUDIT
#SBATCH --account=fdb@cpu
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=results/classical/global_v1/logs/C11G_AUDIT_%j.out
#SBATCH --error=results/classical/global_v1/logs/C11G_AUDIT_%j.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

mkdir -p \
  results/classical/global_v1/modal_augmented/analysis \
  results/classical/global_v1/logs

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PYTHONPATH="$PWD/code/src"

python \
  code/scripts/classical/c11g_audit_augmented_modes.py \
  | tee \
  results/classical/global_v1/modal_augmented/analysis/C11G_ANALYSIS.out
