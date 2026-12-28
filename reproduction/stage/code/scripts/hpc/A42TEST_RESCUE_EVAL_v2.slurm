#!/bin/bash
#SBATCH --job-name=A42V2_EVAL
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/learning/global_pinn/A42_offgrid_rescue_v2/slurm_logs/%x_%j.out
#SBATCH --error=results/learning/global_pinn/A42_offgrid_rescue_v2/slurm_logs/%x_%j.err
set -euo pipefail
source "$WORK/Part_III/code/scripts/hpc/A42TEST_COMMON_v1.sh"
python code/scripts/learning/a42test_rescue_evaluate_v2.py
