#!/bin/bash
#SBATCH --job-name=C28M_AUDIT
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --array=0-2%3
#SBATCH --output=results/logs/C28M_AUDIT_%A_%a.out
#SBATCH --error=results/logs/C28M_AUDIT_%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1

SEEDS=(12345 23456 34567)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

BASE="A_N030_seed${SEED}_steps10000"
RUN="${BASE}_wrel0200_mphys256"

python -m code.scripts.learning.c28m_spectral_audit_v1 \
  --seed "$SEED" --relative-weight 0.20

test -s "results/learning/global_pinn/C28M_stratified_v1_spectral_audit/$RUN/status.json"

python -m code.scripts.learning.c28m_full_modal_audit_v1 \
  --branch A --budget 30 --seed "$SEED" --steps 10000

test -s "results/learning/global_pinn/C28M_WREL0200_MODAL_V1/$BASE/status.json"

echo "C28M SPECTRAL + MODAL: PASS seed=$SEED"
