#!/bin/bash
#SBATCH --job-name=C31V27_BRPT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=00:25:00
#SBATCH --output=results/analysis/C31_V27_B34_7SEEDS_EVAL_V1/logs/REPORT_%j.out
#SBATCH --error=results/analysis/C31_V27_B34_7SEEDS_EVAL_V1/logs/REPORT_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
python -B code/scripts/analysis/c31_v27_report.py --preflight
python -B code/scripts/analysis/c31_v27_report.py --write
