#!/bin/bash
#SBATCH --job-name=C31V31_PBL
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=03:30:00
#SBATCH --array=0-1%2
#SBATCH --output=results/analysis/C31_V31_FINAL_INDEPENDENT_V1/logs/PINN_%A_%a.out
#SBATCH --error=results/analysis/C31_V31_FINAL_INDEPENDENT_V1/logs/PINN_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "$SLURM_ARRAY_TASK_ID" in
  0) BRANCH=A ;;
  1) BRANCH=B ;;
  *) echo 'Invalid array ID'; exit 2 ;;
esac
python -B code/scripts/analysis/c31_v31_final.py --preflight
python -B code/scripts/analysis/c31_v31_final.py --infer "$BRANCH" --reps 50
