#!/bin/bash
#SBATCH --job-name=C31B6ROOT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-1%2
#SBATCH --output=results/analysis/C31_b34_root_acceptance_v6/slurm_logs/%x_%A_%a.out
#SBATCH --error=results/analysis/C31_b34_root_acceptance_v6/slurm_logs/%x_%A_%a.err
set -euo pipefail
cd "$WORK/Part_III"
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python code/scripts/analysis/c31_b34_root_acceptance_v6.py --task-index "$SLURM_ARRAY_TASK_ID"
