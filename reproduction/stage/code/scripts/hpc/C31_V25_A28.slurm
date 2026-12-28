#!/bin/bash
#SBATCH --job-name=C31V25_A28
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=02:30:00
#SBATCH --array=0-1%2
#SBATCH --output=results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1/logs/A28_%A_%a.out
#SBATCH --error=results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1/logs/A28_%A_%a.err
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
SEEDS=(23456 34567)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
echo "V25 A28 seed=$SEED"
python -m code.scripts.learning.c31_v25_c28s_train --branch A --budget 30 --core-scale 1.0 --seed "$SEED" --steps 10000 --relative-weight 0.20
python -B code/scripts/analysis/c31_v25_protocol.py --stage c28 --seed "$SEED"
echo "V25 A28 PASS seed=$SEED"
