#!/bin/bash
#SBATCH --job-name=C31V48AQC
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=00:45:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
python -B code/scripts/analysis/c31_v48a_qc_reconcile_v1.py --run
