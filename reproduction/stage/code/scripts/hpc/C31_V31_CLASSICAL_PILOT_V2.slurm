#!/bin/bash
#SBATCH --job-name=C31V31P2
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH --array=0-1
#SBATCH --output=results/analysis/C31_V31_FINAL_INDEPENDENT_V1/logs/CPIL2_%A_%a.out
#SBATCH --error=results/analysis/C31_V31_FINAL_INDEPENDENT_V1/logs/CPIL2_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then CHUNK=0; else CHUNK=100; fi
python -B code/scripts/analysis/c31_v31_classical_candidates_v2.py --chunk "$CHUNK" --pilot
