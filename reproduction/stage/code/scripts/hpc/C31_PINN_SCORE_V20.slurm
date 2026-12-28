#!/bin/bash
#SBATCH --job-name=C31SCORE20
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --open-mode=append

cd "$WORK/Part_III" || exit 2
module load pytorch-gpu/py3/2.1.1 || exit 2
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B code/scripts/analysis/c31_pinn_direct_v20.py --score
