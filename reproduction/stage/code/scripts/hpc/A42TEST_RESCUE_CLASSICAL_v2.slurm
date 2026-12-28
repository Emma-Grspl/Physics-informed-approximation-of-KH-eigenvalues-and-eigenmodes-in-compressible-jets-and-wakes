#!/bin/bash
#SBATCH --job-name=A42V2_ROOT
#SBATCH --account=fdb@cpu
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --array=3,5,27,29%2
#SBATCH --output=results/learning/global_pinn/A42_offgrid_rescue_v2/slurm_logs/%x_%A_%a.out
#SBATCH --error=results/learning/global_pinn/A42_offgrid_rescue_v2/slurm_logs/%x_%A_%a.err
set -euo pipefail
source "$WORK/Part_III/code/scripts/hpc/A42TEST_COMMON_v1.sh"
python code/scripts/classical/a42test_rescue_solve_v2.py --task-id "$SLURM_ARRAY_TASK_ID"
