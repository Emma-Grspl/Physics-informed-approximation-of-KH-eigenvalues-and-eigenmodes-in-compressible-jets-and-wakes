#!/bin/bash
#SBATCH --job-name=C31V25_REPORT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1/logs/REPORT_%j.out
#SBATCH --error=results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1/logs/REPORT_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
python -B code/scripts/analysis/c31_v25_eval.py --summary
