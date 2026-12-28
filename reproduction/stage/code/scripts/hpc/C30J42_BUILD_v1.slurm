#!/bin/bash
#SBATCH --job-name=C30J42_BUILD
#SBATCH --account=fdb@cpu
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/learning/global_pinn/C30J42_joint_v1/slurm_logs/%x_%j.out
#SBATCH --error=results/learning/global_pinn/C30J42_joint_v1/slurm_logs/%x_%j.err

set -euo pipefail
source "$WORK/Part_III/code/scripts/hpc/C30J42_COMMON_v1.sh"
python code/scripts/learning/c30j42_build_joint_anchors_v1.py
