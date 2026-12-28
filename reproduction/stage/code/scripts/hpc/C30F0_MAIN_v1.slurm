#!/bin/bash
#SBATCH --job-name=C30F0_MAIN
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/C30F0_MAIN_%j.out
#SBATCH --error=results/logs/C30F0_MAIN_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1

python -m code.scripts.learning.c30f0_train_modehead_v1 \
  --branch A \
  --budget 30 \
  --core-scale 1.0 \
  --seed 12345 \
  --steps 2000 \
  --relative-weight 0.20

RUN="A_N030_seed12345_steps2000_wrel0200_f0mode"

test -s \
  "results/learning/global_pinn/C30F0_modehead_v1_train/$RUN/checkpoint.pt"

echo "C30-F0 MAIN: PASS"
