#!/bin/bash
#SBATCH --job-name=C10G_COND
#SBATCH --account=fdb@cpu
#SBATCH --array=0-25%10
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=results/classical/global_v1/logs/C10G_COND_%A_%a.out
#SBATCH --error=results/classical/global_v1/logs/C10G_COND_%A_%a.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

mkdir -p \
  results/classical/global_v1/logs \
  results/classical/global_v1/spectral_conditioning/shards

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PYTHONPATH="$PWD/code/src"

python \
  code/scripts/classical/c10g_audit_unresolved_conditioning.py \
  --chunk-id "$SLURM_ARRAY_TASK_ID" \
  --chunk-size 5
