#!/bin/bash
#SBATCH --job-name=C31B35JOINT
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=09:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
ACTION="${1:?pilot or train}"
VARIANT="${2:?joint34 or joint34plus128}"
STEPS="${3:?number of steps}"
case "$ACTION" in pilot|train);; *) echo 'invalid action' >&2;exit 2;; esac
case "$VARIANT" in joint34|joint34plus128);; *) echo 'invalid variant' >&2;exit 2;; esac
python -B code/scripts/learning/c31_b35_joint_compare_v1.py "$ACTION" --variant "$VARIANT" --steps "$STEPS" --lr 2e-5
