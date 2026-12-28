#!/bin/bash
#SBATCH --job-name=C31V29_REPORT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=results/analysis/C31_V29_B34_REPEATABILITY_V1/logs/REPORT_%j.out
#SBATCH --error=results/analysis/C31_V29_B34_REPEATABILITY_V1/logs/REPORT_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
python -B code/scripts/analysis/c31_v29_report.py --preflight
python -B code/scripts/analysis/c31_v29_report.py --write
echo 'V29 REPETABILITY REPORT COMPLETE'
