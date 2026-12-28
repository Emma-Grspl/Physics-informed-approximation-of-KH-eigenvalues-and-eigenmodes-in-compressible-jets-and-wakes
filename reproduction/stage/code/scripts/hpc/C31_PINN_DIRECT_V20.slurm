#!/bin/bash
#SBATCH --job-name=C31PINN20
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --open-mode=append

cd "$WORK/Part_III" || exit 2
module load pytorch-gpu/py3/2.1.1 || exit 2
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [ "${SLURM_ARRAY_TASK_ID:-}" = '0' ]; then
    BRANCH=A
elif [ "${SLURM_ARRAY_TASK_ID:-}" = '1' ]; then
    BRANCH=B
else
    echo 'STOP: invalid array ID' >&2
    exit 2
fi
python -B code/scripts/analysis/c31_pinn_direct_v20.py --run "$BRANCH"
