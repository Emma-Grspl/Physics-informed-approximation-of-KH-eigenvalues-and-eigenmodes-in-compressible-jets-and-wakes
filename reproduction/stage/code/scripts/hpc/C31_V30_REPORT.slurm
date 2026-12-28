#!/bin/bash
#SBATCH --job-name=C31V30_REPORT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
#SBATCH --output=results/analysis/C31_V30_A42_REPEATABILITY_EVAL_V1/logs/REPORT_%j.out
#SBATCH --error=results/analysis/C31_V30_A42_REPEATABILITY_EVAL_V1/logs/REPORT_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B code/scripts/analysis/c31_v30_report.py --write
python -B code/scripts/analysis/c31_v30_policy.py --verify
echo "V30 REPORT PASS"
