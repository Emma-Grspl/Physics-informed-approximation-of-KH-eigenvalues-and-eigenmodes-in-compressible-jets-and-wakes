#!/bin/bash
#SBATCH --job-name=C13G_MODAL
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C13G_MODAL_%j.out
#SBATCH --error=results/logs/C13G_MODAL_%j.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

mkdir -p \
  results/learning/global_pinn/C13g \
  results/logs

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}"

python \
  code/scripts/learning/c13g_audit_full_modal_holdout.py \
  | tee \
  results/learning/global_pinn/C13g/C13G_ANALYSIS.out
