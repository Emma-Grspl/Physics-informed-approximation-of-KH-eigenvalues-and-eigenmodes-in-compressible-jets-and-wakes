#!/bin/bash
#SBATCH --job-name=C30F0_AUDIT
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/C30F0_AUDIT_%j.out
#SBATCH --error=results/logs/C30F0_AUDIT_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1

BASE="A_N030_seed12345_steps2000"
RUN="${BASE}_wrel0200_f0mode"

python -m code.scripts.learning.c30f0_spectral_audit_v1 \
  --seed 12345 \
  --relative-weight 0.20

test -s \
  "results/learning/global_pinn/C30F0_modehead_v1_spectral_audit/$RUN/status.json"

python -m code.scripts.learning.c30f0_full_modal_audit_v1 \
  --branch A \
  --budget 30 \
  --seed 12345 \
  --steps 2000

test -s \
  "results/learning/global_pinn/C30F0_MODAL_V1/$BASE/status.json"

echo "C30-F0 SPECTRAL AND MODAL AUDIT: PASS"
