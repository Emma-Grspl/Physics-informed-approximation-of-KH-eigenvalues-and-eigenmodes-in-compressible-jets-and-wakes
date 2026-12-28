#!/bin/bash
#SBATCH --job-name=C31V57PINN
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
BRANCH="${1:?required A or B}"
case "$BRANCH" in A|B) ;; *) echo 'Unsupported branch' >&2; exit 2;; esac
python -B code/scripts/analysis/c31_v57_pinn_direct_v1.py --branch "$BRANCH"
