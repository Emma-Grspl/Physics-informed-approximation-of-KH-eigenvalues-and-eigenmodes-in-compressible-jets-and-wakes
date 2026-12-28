#!/bin/bash
#SBATCH --job-name=C31V33SR
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=02:30:00
#SBATCH --array=0-199%4
#SBATCH --output=results/analysis/C31_V33_V19_PINN_SEEDED_4000_V1/logs/RUN_%A_%a.out
#SBATCH --error=results/analysis/C31_V33_V19_PINN_SEEDED_4000_V1/logs/RUN_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B code/scripts/analysis/c31_v33_v19.py --run-chunk "$SLURM_ARRAY_TASK_ID"
