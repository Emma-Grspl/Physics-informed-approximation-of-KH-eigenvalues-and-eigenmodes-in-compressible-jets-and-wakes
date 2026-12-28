#!/bin/bash
#SBATCH --job-name=C31CERT16
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --open-mode=append

cd "$WORK/Part_III" || exit 2
module load pytorch-gpu/py3/2.1.1 || exit 2
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "STOP: missing SLURM_ARRAY_TASK_ID" >&2
    exit 2
fi
python -B code/scripts/analysis/c31_oracle_certify_v16.py \
  --task-index "$SLURM_ARRAY_TASK_ID" --extra 20
