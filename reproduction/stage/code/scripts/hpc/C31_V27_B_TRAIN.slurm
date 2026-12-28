#!/bin/bash
#SBATCH --job-name=C31V27_BTR
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=02:30:00
#SBATCH --array=0-6%2
#SBATCH --output=results/analysis/C31_V27_B34_7SEEDS_EVAL_V1/logs/TRAIN_%A_%a.out
#SBATCH --error=results/analysis/C31_V27_B34_7SEEDS_EVAL_V1/logs/TRAIN_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
SEEDS=(45678 56789 67890 78901 89012 90123 91234)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
OUT="results/learning/global_pinn/C31_V27_B34_7SEEDS_TRAIN_V1/B_N034_seed${SEED}_steps10000"
if [ -e "$OUT" ]; then echo "STOP: existing run directory $OUT"; exit 2; fi
python -m code.scripts.learning.c31_v27_c26_train_v1 \
  --branch B --budget 34 --seed "$SEED" --steps 10000
python -B code/scripts/analysis/c31_v27_policy.py --trained "$SEED"
echo "V27 B TRAIN PASS seed=$SEED"
