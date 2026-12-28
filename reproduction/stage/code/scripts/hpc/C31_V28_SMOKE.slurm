#!/bin/bash
#SBATCH --job-name=C31V28_SMOKE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=results/analysis/C31_V28_A42_ABLATIONS_EVAL_V1/logs/SMOKE_%A_%a.out
#SBATCH --error=results/analysis/C31_V28_A42_ABLATIONS_EVAL_V1/logs/SMOKE_%A_%a.err
#SBATCH --array=0-3%2
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "START C31V28 SMOKE job=$SLURM_JOB_ID array=${SLURM_ARRAY_TASK_ID:-none}"
SEEDS=(23456 34567)
VARIANTS=(V28_1_COLL V28_2_ROBIN)
SEED="${SEEDS[$((SLURM_ARRAY_TASK_ID / 2))]}"
VARIANT="${VARIANTS[$((SLURM_ARRAY_TASK_ID % 2))]}"
export C31_V28_SEED="$SEED" C31_V28_VARIANT="$VARIANT"
python -B code/scripts/learning/c31_v28_joint_train.py --steps 2
python -B code/scripts/analysis/c31_v28_policy.py --joint "$VARIANT" --seed "$SEED" --smoke
echo "PASS C31V28 SMOKE job=$SLURM_JOB_ID"
