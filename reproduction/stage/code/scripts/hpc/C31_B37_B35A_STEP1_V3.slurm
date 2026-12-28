#!/bin/bash
#SBATCH --job-name=C31B37V3
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
set -euo pipefail
METHOD="${1:?pcgrad or vanilla required}"
case "$METHOD" in pcgrad|vanilla) ;; *) echo "invalid method" >&2; exit 2;; esac
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=1
python -B code/scripts/learning/c31_b37_b35a_step1_replay_v3.py replay --method "$METHOD"
