#!/bin/bash
#SBATCH --job-name=C28M_SMOKE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/C28M_SMOKE_%j.out
#SBATCH --error=results/logs/C28M_SMOKE_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1

python -m code.scripts.learning.c28m_train_stratified_v1 \
  --branch A --budget 30 --core-scale 1.0 \
  --relative-weight 0.20 --seed 987654 --steps 2

test -s results/learning/global_pinn/C28M_stratified_v1_train/A_N030_seed987654_steps2_wrel0200_mphys256/checkpoint.pt
echo "C28M SMOKE: PASS"
