#!/bin/bash
#SBATCH --job-name=C31_1PT_B
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --output=results/analysis/C31_onepoint_v1/slurm_logs/%x_%j.out
#SBATCH --error=results/analysis/C31_onepoint_v1/slurm_logs/%x_%j.err
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
cd "$WORK/Part_III"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/c31_onepoint_run_v1.py --branch B --b-seed 12345 --random-trials 4 --pinn-reps 50
