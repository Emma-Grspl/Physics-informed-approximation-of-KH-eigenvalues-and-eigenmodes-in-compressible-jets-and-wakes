#!/bin/bash
#SBATCH --job-name=A42TEST_ROOT
#SBATCH --account=fdb@cpu
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-79%4
#SBATCH --output=results/learning/global_pinn/A42_offgrid_v1/slurm_logs/%x_%A_%a.out
#SBATCH --error=results/learning/global_pinn/A42_offgrid_v1/slurm_logs/%x_%A_%a.err
set -euo pipefail
source "$WORK/Part_III/code/scripts/hpc/A42TEST_COMMON_v1.sh"
python code/scripts/classical/a42test_solve_v1.py --task-id "$SLURM_ARRAY_TASK_ID"
