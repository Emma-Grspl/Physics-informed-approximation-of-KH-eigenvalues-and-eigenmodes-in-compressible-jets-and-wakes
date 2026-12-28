#!/bin/bash
#SBATCH --job-name=C31V49ADP
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
if [[ "${1:-}" == 'pilot' ]]; then
    python -B code/scripts/analysis/c31_v49_adaptive_recovery_v1.py --pilot
elif [[ "${1:-}" == 'l40' ]]; then
    python -B code/scripts/analysis/c31_v49_adaptive_recovery_v1.py --l40-pilot
elif [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    python -B code/scripts/analysis/c31_v49_adaptive_recovery_v1.py --chunk "$SLURM_ARRAY_TASK_ID"
else
    echo 'STOP: pass pilot, l40 or SLURM_ARRAY_TASK_ID' >&2
    exit 2
fi
