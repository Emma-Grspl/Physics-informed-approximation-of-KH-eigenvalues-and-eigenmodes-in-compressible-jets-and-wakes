#!/bin/bash
#SBATCH --job-name=C30J42_CLASSICAL
#SBATCH --account=fdb@cpu
#SBATCH --time=09:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-11%4
#SBATCH --output=results/learning/global_pinn/C30J42_joint_v1/slurm_logs/%x_%A_%a.out
#SBATCH --error=results/learning/global_pinn/C30J42_joint_v1/slurm_logs/%x_%A_%a.err

set -euo pipefail
source "$WORK/Part_III/code/scripts/hpc/C30J42_COMMON_v1.sh"
python code/scripts/classical/c30j42_solve_and_reconstruct_v1.py --candidate-id "$SLURM_ARRAY_TASK_ID"
