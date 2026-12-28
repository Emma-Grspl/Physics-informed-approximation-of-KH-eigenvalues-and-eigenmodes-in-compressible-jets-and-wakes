#!/bin/bash
#SBATCH --job-name=B42_C2_MODAL
#SBATCH --partition=gpu_p13
#SBATCH --account=fdb@v100
#SBATCH --constraint=v100-32g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=results/learning/global_pinn/C31_B42_C2_MODAL_REFINEMENT_V1/logs/%x_%A_%a.out
#SBATCH --error=results/learning/global_pinn/C31_B42_C2_MODAL_REFINEMENT_V1/logs/%x_%A_%a.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

RUN="results/learning/global_pinn/C31_B42_C2_MODAL_REFINEMENT_V1"

sha256sum -c "$RUN/logs/SOURCES.sha256"

sha256sum -c --quiet \
    results/analysis/C31_B42_C2_BASELINE_V55_FREEZE_V1/SOURCES.sha256

SEEDS=(34567 12345 54321)

python -B \
    code/scripts/learning/c31_b42_c2_modal_refinement_v1.py \
    --seed "${SEEDS[$SLURM_ARRAY_TASK_ID]}"

