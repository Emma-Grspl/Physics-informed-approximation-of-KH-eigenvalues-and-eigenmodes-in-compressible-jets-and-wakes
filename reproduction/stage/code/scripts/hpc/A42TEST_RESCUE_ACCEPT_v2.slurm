#!/bin/bash
#SBATCH --job-name=A42V2_ACCEPT
#SBATCH --account=fdb@cpu
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/learning/global_pinn/A42_offgrid_rescue_v2/slurm_logs/%x_%j.out
#SBATCH --error=results/learning/global_pinn/A42_offgrid_rescue_v2/slurm_logs/%x_%j.err
set -euo pipefail
source "$WORK/Part_III/code/scripts/hpc/A42TEST_COMMON_v1.sh"
python code/scripts/analysis/a42test_rescue_accept_v2.py
