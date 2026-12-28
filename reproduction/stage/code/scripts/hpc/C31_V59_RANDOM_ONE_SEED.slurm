#!/bin/bash
#SBATCH --job-name=C31V59RAND
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:-}" in
  pilot) python -B code/scripts/analysis/c31_v59_random_shooting_v1.py --pilot ;;
  chunk) test -n "${SLURM_ARRAY_TASK_ID:-}"; python -B code/scripts/analysis/c31_v59_random_shooting_v1.py --chunk "$SLURM_ARRAY_TASK_ID" ;;
  *) echo 'Usage: sbatch ... .slurm pilot|chunk' >&2; exit 2 ;;
esac
