#!/bin/bash
#SBATCH --job-name=C28S_AUDIT
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:45:00
#SBATCH --output=results/logs/C28S_AUDIT_%j.out
#SBATCH --error=results/logs/C28S_AUDIT_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1

for WEIGHT in 0.01 0.05 0.20; do
    for SEED in 12345 23456 34567; do
        echo "AUDIT weight=$WEIGHT seed=$SEED"

        python -m code.scripts.learning.c28s_spectral_audit_v1 \
          --seed "$SEED" \
          --relative-weight "$WEIGHT"
    done
done

echo "C28-S NINE SPECTRAL AUDITS: PASS"
