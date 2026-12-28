#!/bin/bash
#SBATCH --job-name=C31V56BMODE
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
MODE="${1:?expected pilot or chunk}"
if [ "$MODE" = pilot ]; then
  python -B code/scripts/analysis/c31_v56b_recover_l40_modes_v1.py --pilot
elif [ "$MODE" = chunk ]; then
  test -n "${SLURM_ARRAY_TASK_ID:-}"
  python -B code/scripts/analysis/c31_v56b_recover_l40_modes_v1.py --chunk "$SLURM_ARRAY_TASK_ID"
else
  echo 'STOP: expected pilot or chunk' >&2; exit 2
fi
