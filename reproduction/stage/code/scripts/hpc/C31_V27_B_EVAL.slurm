#!/bin/bash
#SBATCH --job-name=C31V27_BEV
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=02:30:00
#SBATCH --array=0-6%2
#SBATCH --output=results/analysis/C31_V27_B34_7SEEDS_EVAL_V1/logs/EVAL_%A_%a.out
#SBATCH --error=results/analysis/C31_V27_B34_7SEEDS_EVAL_V1/logs/EVAL_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
SEEDS=(45678 56789 67890 78901 89012 90123 91234)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
python -B code/scripts/analysis/c31_v27_eval.py --run-and-score "$SEED"
echo "V27 B EVAL PASS seed=$SEED"
