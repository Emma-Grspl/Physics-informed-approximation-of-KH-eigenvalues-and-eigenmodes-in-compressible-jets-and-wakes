#!/bin/bash
#SBATCH --job-name=C31V29_BEVAL
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH --array=0-2%2
#SBATCH --output=results/analysis/C31_V29_B34_REPEATABILITY_V1/logs/EVAL_%A_%a.out
#SBATCH --error=results/analysis/C31_V29_B34_REPEATABILITY_V1/logs/EVAL_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
REPS=(1 2 3)
REP=${REPS[$SLURM_ARRAY_TASK_ID]}
python -B code/scripts/analysis/c31_v29_eval.py --run-and-score "$REP"
echo "V29 EVAL COMPLETE rep=$REP"
