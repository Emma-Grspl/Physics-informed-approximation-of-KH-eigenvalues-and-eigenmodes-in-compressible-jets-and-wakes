#!/bin/bash
#SBATCH --job-name=C31V66B37
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
case "${1:?audit, pcgrad or vanilla}" in
 audit)
   exec python -B code/scripts/analysis/c31_v66_pcgrad_direction_audit_v1.py audit --models B34 B35_A;;
 pcgrad|vanilla)
   METHOD="$1"
   STEPS="${2:-50}"
   exec python -B code/scripts/learning/c31_b37_pcgrad_pilot_v1.py pilot --method "$METHOD" --steps "$STEPS" --lr 2e-6;;
 *) echo 'STOP: unknown action' >&2;exit 2;;
esac
