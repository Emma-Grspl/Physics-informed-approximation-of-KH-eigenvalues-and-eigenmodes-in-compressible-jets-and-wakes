#!/bin/bash
#SBATCH --job-name=C31B36JOINT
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
ACTION="${1:?physics, pilot or train}"
case "$ACTION" in
    physics) exec python -B code/scripts/learning/c31_b36_constrained_joint_v1.py physics;;
    pilot|train)
        VARIANT="${2:?stable34 or balanced162}"
        STEPS="${3:?steps}"
        case "$VARIANT" in stable34|balanced162);; *) echo 'unknown variant' >&2;exit 2;; esac
        exec python -B code/scripts/learning/c31_b36_constrained_joint_v1.py "$ACTION" \
            --variant "$VARIANT" --steps "$STEPS" --lr 5e-6 --eval-every 250;;
    *) echo 'unknown action' >&2;exit 2;;
esac
