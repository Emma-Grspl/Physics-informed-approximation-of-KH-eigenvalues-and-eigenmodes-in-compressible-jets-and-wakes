#!/bin/bash
#SBATCH --job-name=B42_FULL_SEED
#SBATCH --partition=gpu_p13
#SBATCH --account=fdb@v100
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=results/learning/global_pinn/C31_B42_C2_FULL_SEED_ROBUSTNESS_V1/logs/%x_%A_%a.out
#SBATCH --error=results/learning/global_pinn/C31_B42_C2_FULL_SEED_ROBUSTNESS_V1/logs/%x_%A_%a.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

RUN="results/learning/global_pinn/C31_B42_C2_FULL_SEED_ROBUSTNESS_V1"

sha256sum -c "$RUN/logs/SOURCES.sha256"

case "$SLURM_ARRAY_TASK_ID" in
    0) SEED=12345 ;;
    1) SEED=54321 ;;
    *) exit 1 ;;
esac

python -B \
    code/scripts/learning/c31_b42_c2_full_seed_pipeline_v1.py \
    --seed "$SEED"

