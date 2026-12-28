#!/bin/bash
#SBATCH --job-name=B42_C2_REF_V2
#SBATCH --partition=gpu_p13
#SBATCH --account=fdb@v100
#SBATCH --constraint=v100-32g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=results/analysis/C31_B42_C2_DIRECT_REF2000_V2/logs/%x_%j.out
#SBATCH --error=results/analysis/C31_B42_C2_DIRECT_REF2000_V2/logs/%x_%j.err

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
    C31_B42_ATLAS_C2_V1 \
    C31_B42_ATLAS_C2_PHYSICS_V1
do
    sha256sum -c "$BASE/$CAMPAIGN/logs/SOURCES.sha256"
done

sha256sum -c \
    results/analysis/C31_B42_C2_DIRECT_REF2000_V2/logs/SOURCES.sha256

python -B \
    code/scripts/analysis/c31_b42_c2_direct_ref2000_v2.py

