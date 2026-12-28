#!/bin/bash
#SBATCH --job-name=C31V25_BEVAL
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH --array=0-1%2
#SBATCH --output=results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1/logs/BEVAL_%A_%a.out
#SBATCH --error=results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1/logs/BEVAL_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
SEEDS=(12345 23456)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
echo "V25 BEVAL seed=$SEED"
python -B code/scripts/analysis/c31_v25_eval.py --run-and-score B "$SEED"
echo "V25 BEVAL PASS seed=$SEED"
