#!/bin/bash
#SBATCH --job-name=C14M_A24M
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C14M_A24M_%j.out
#SBATCH --error=results/logs/C14M_A24M_%j.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}"

python \
  code/scripts/learning/c14i_audit_A_corefactor.py \
  --branch A \
  --budget 24 \
  --seed 12345 \
  --steps 10000 \
  --core-scale 1.0
