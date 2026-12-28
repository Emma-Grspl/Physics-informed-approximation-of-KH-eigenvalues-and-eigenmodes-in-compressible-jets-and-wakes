#!/bin/bash
#SBATCH --job-name=B41_RECOVERY
#SBATCH --partition=gpu_p13
#SBATCH --account=fdb@v100
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=results/learning/global_pinn/C31_B41_SEED12345_LOCAL_RECOVERY_V1/logs/%x_%j.out
#SBATCH --error=results/learning/global_pinn/C31_B41_SEED12345_LOCAL_RECOVERY_V1/logs/%x_%j.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

RUN="results/learning/global_pinn/C31_B41_SEED12345_LOCAL_RECOVERY_V1"

sha256sum -c --quiet "$RUN/logs/SOURCES.sha256"

python -B \
    code/scripts/learning/c31_b41_seed12345_local_recovery_v1.py

