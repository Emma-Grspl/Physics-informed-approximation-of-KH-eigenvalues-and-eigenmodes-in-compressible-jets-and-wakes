#!/bin/bash
#SBATCH --job-name=C10F_REF
#SBATCH --account=fdb@cpu
#SBATCH --array=0-156%20
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=results/classical/global_v1/logs/C10F_REF_%A_%a.out
#SBATCH --error=results/classical/global_v1/logs/C10F_REF_%A_%a.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

mkdir -p \
  results/classical/global_v1/logs \
  results/classical/global_v1/spectral_refinement/shards

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PYTHONPATH="$PWD/code/src"

python \
  code/scripts/classical/c10f_refine_spectral_roots.py \
  --chunk-id "$SLURM_ARRAY_TASK_ID" \
  --chunk-size 10
