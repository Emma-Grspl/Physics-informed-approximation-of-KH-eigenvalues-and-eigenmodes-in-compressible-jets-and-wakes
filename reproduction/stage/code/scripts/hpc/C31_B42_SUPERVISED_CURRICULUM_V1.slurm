#!/bin/bash
#SBATCH --job-name=B42_SUP
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=results/learning/global_pinn/C31_B42_SUPERVISED_CURRICULUM_V1/logs/%x_%A_%a.out
#SBATCH --error=results/learning/global_pinn/C31_B42_SUPERVISED_CURRICULUM_V1/logs/%x_%A_%a.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

OLD="results/learning/global_pinn/C31_B42_STRICT_JOINT_V1"

RUN="results/learning/global_pinn/C31_B42_SUPERVISED_CURRICULUM_V1"

sha256sum -c "$OLD/logs/SOURCES.sha256"
sha256sum -c "$RUN/logs/SOURCES.sha256"

case "$SLURM_ARRAY_TASK_ID" in
    0) VARIANT="SUP_STANDARD" ;;
    1) VARIANT="SUP_BALANCED_CI" ;;
    *) exit 1 ;;
esac

python -B \
    code/scripts/learning/c31_b42_supervised_curriculum_v1.py \
    --variant "$VARIANT" \
    --steps 4000

