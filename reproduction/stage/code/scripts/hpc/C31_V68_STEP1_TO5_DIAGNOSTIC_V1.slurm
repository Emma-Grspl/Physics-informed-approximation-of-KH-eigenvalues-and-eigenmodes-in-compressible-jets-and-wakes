#!/bin/bash
#SBATCH --job-name=C31V68B37
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
set -euo pipefail
METHOD="${1:?pcgrad or vanilla required}"
case "$METHOD" in pcgrad|vanilla) ;; *) echo "V68_STOP: method must be pcgrad or vanilla" >&2; exit 2;; esac
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
exec python -B code/scripts/analysis/c31_v68_b37_step1_to5_diagnostic_v1.py run --method "$METHOD"
