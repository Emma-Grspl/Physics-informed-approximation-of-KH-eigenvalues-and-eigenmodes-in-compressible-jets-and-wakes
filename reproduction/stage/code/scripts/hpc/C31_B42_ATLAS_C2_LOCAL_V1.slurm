#!/bin/bash
#SBATCH --job-name=B42_C2_LOCAL
#SBATCH --partition=gpu_p13
#SBATCH --account=fdb@v100
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=results/learning/global_pinn/C31_B42_ATLAS_C2_V1/logs/%x_%A_%a.out
#SBATCH --error=results/learning/global_pinn/C31_B42_ATLAS_C2_V1/logs/%x_%A_%a.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

BASE="results/learning/global_pinn"

for CAMPAIGN in \
    C31_B42_STRICT_JOINT_V1 \
    C31_B42_SUPERVISED_CURRICULUM_V1 \
    C31_B42_LBFGS_CAPACITY_V1 \
    C31_B42_FEASIBILITY_V1 \
    C31_B42_ATLAS_C2_V1
do
    sha256sum -c "$BASE/$CAMPAIGN/logs/SOURCES.sha256"
done

python -B \
    code/scripts/learning/c31_b42_atlas_c2_local_v1.py \
    --expert "$SLURM_ARRAY_TASK_ID"

