#!/bin/bash
#SBATCH --job-name=C31C40V7
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=results/analysis/C31_cold40_v7/slurm_logs/%x_%A_%a.out
#SBATCH --error=results/analysis/C31_cold40_v7/slurm_logs/%x_%A_%a.err
set -euo pipefail
cd "$WORK/Part_III"
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/c31_cold40_run_v7.py --sample-id "$SLURM_ARRAY_TASK_ID"
