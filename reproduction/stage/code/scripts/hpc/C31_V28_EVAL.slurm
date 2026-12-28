#!/bin/bash
#SBATCH --job-name=C31V28_EVAL
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH --output=results/analysis/C31_V28_A42_ABLATIONS_EVAL_V1/logs/EVAL_%A_%a.out
#SBATCH --error=results/analysis/C31_V28_A42_ABLATIONS_EVAL_V1/logs/EVAL_%A_%a.err
#SBATCH --array=0-3%2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "START C31V28 EVAL job=$SLURM_JOB_ID array=${SLURM_ARRAY_TASK_ID:-none}"
SEEDS=(23456 34567)
VARIANTS=(V28_1_COLL V28_2_ROBIN)
SEED="${SEEDS[$((SLURM_ARRAY_TASK_ID / 2))]}"
VARIANT="${VARIANTS[$((SLURM_ARRAY_TASK_ID % 2))]}"
python -B code/scripts/analysis/c31_v28_eval.py --variant "$VARIANT" --seed "$SEED"
echo "PASS C31V28 EVAL job=$SLURM_JOB_ID"
