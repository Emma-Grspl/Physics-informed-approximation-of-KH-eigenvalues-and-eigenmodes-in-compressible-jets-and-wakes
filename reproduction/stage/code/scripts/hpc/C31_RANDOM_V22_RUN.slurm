#!/bin/bash
#SBATCH --job-name=C31RND22
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
# Logs are passed via sbatch --output/--error to avoid relying on empty directories.
set -euo pipefail
cd "${WORK:?Missing WORK}/Part_III"
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ "${C31_V22_KIND:-}" == 'pilot' ]]; then
    python -B code/scripts/analysis/c31_random_shooting_v22.py --pilot
elif [[ "${C31_V22_KIND:-}" == 'full' ]]; then
    python -B code/scripts/analysis/c31_random_shooting_v22.py --run-chunk "${SLURM_ARRAY_TASK_ID:?Missing task ID}"
else
    echo 'STOP: C31_V22_KIND pilot/full missing' >&2
    exit 2
fi
