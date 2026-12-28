#!/bin/bash
#SBATCH --job-name=B_C2_N_FINE
#SBATCH --partition=gpu_p13
#SBATCH --account=fdb@v100
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=results/learning/global_pinn/C31_B_C2_N_ABLATION_FINE_V1/logs/%x_%A_%a.out
#SBATCH --error=results/learning/global_pinn/C31_B_C2_N_ABLATION_FINE_V1/logs/%x_%A_%a.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

RUN="results/learning/global_pinn/C31_B_C2_N_ABLATION_FINE_V1"

sha256sum -c --quiet "$RUN/logs/SOURCES.sha256"

BUDGETS=(41 40 39)

SEEDS=(34567 12345 54321)

TASK="$SLURM_ARRAY_TASK_ID"

N="${BUDGETS[$((TASK / 3))]}"

SEED="${SEEDS[$((TASK % 3))]}"

echo "N_ABLATION_START N=$N SEED=$SEED TASK=$TASK"

python -B \
    code/scripts/learning/c31_b_c2_n_ablation_fine_pipeline_v1.py \
    --N "$N" \
    --seed "$SEED"

echo "N_ABLATION_TASK_EXIT_SUCCESS N=$N SEED=$SEED"

