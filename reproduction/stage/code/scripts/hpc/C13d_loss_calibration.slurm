#!/bin/bash
#SBATCH --job-name=C13D_CAL
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C13D_CAL_%j.out
#SBATCH --error=results/logs/C13D_CAL_%j.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

mkdir -p \
  results/learning/global_pinn/C13d \
  results/logs

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}"

python \
  code/scripts/learning/c13d_calibrate_losses.py \
  | tee \
  results/learning/global_pinn/C13d/C13D_ANALYSIS.out
