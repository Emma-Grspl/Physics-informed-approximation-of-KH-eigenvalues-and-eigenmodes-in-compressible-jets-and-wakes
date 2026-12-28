#!/bin/bash
#SBATCH --job-name=C11F_MODE
#SBATCH --account=fdb@cpu
#SBATCH --array=0-20%20
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=results/classical/global_v1/logs/C11F_MODE_%A_%a.out
#SBATCH --error=results/classical/global_v1/logs/C11F_MODE_%A_%a.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

mkdir -p \
  results/classical/global_v1/modal_recovery/slices \
  results/classical/global_v1/logs

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PYTHONPATH="$PWD/code/src"

python \
  code/scripts/classical/c11f_produce_recovered_modes.py \
  --task "$SLURM_ARRAY_TASK_ID" \
  --slices-per-task 2 \
  --resume
