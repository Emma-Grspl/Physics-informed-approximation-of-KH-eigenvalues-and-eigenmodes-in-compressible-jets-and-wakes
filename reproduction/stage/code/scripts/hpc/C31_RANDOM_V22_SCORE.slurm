#!/bin/bash
#SBATCH --job-name=C31SCORE22
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail
cd "${WORK:?Missing WORK}/Part_III"
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ "${C31_V22_SCORE_KIND:-}" == 'score' ]];then
    if [[ "${SLURM_ARRAY_TASK_ID:?}" == 0 ]];then B=A; else B=B;fi
    python -B code/scripts/analysis/c31_random_shooting_v22.py --score-branch "$B"
elif [[ "${C31_V22_SCORE_KIND:-}" == 'summary' ]];then
    python -B code/scripts/analysis/c31_random_shooting_v22.py --summarize
else
    echo 'STOP: invalid C31_V22_SCORE_KIND' >&2
    exit 2
fi
