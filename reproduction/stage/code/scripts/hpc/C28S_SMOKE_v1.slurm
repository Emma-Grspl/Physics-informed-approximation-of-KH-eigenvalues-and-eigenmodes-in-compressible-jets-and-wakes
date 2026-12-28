#!/bin/bash
#SBATCH --job-name=C28S_SMOKE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/C28S_SMOKE_%j.out
#SBATCH --error=results/logs/C28S_SMOKE_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1

for WEIGHT in 0.01 0.05 0.20; do
    echo "SMOKE relative-weight=$WEIGHT"

    python -m code.scripts.learning.c28s_train_relative_v1 \
      --branch A \
      --budget 30 \
      --core-scale 1.0 \
      --seed 987654 \
      --steps 2 \
      --relative-weight "$WEIGHT"
done

echo "C28-S SMOKE: PASS"
