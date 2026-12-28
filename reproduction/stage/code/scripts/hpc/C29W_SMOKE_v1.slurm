#!/bin/bash
#SBATCH --job-name=C29W_SMOKE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/C29W_SMOKE_%j.out
#SBATCH --error=results/logs/C29W_SMOKE_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1

for WM in 1.0 2.0; do
    python -m code.scripts.learning.c29w_train_modal_weight_v1 \
      --branch A --budget 30 --core-scale 1.0 \
      --relative-weight 0.20 --modal-weight "$WM" \
      --seed 987654 --steps 2

    TAG=$(printf '%04d' "$(awk "BEGIN {print int($WM*1000)}")")
    test -s "results/learning/global_pinn/C29W_modalweight_v1_train/A_N030_seed987654_steps2_wrel0200_wmode${TAG}/checkpoint.pt"
done

echo "C29-W SMOKE: PASS"
