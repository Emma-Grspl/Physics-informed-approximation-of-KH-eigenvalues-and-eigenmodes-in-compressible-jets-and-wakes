#!/bin/bash
#SBATCH --job-name=C12C_INFO
#SBATCH --account=fdb@cpu
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=results/logs/C12C_INFO_%j.out
#SBATCH --error=results/logs/C12C_INFO_%j.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

mkdir -p \
  results/learning/anchor_design/C12c \
  results/logs

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python \
  code/scripts/learning/c12c_audit_anchor_information.py \
  | tee \
  results/learning/anchor_design/C12c/C12C_ANALYSIS.out
