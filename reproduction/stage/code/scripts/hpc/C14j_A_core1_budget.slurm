#!/bin/bash
#SBATCH --job-name=C14J_ACORE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C14J_ACORE_%A_%a.out
#SBATCH --error=results/logs/C14J_ACORE_%A_%a.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}"

case "$SLURM_ARRAY_TASK_ID" in
    0)
        BUDGET=16
        ;;
    1)
        BUDGET=32
        ;;
    *)
        echo "Invalid task ID: $SLURM_ARRAY_TASK_ID"
        exit 2
        ;;
esac

echo "========================================"
echo "C14j A core=1"
echo "budget = $BUDGET"
echo "seed   = 12345"
echo "========================================"

python \
  code/scripts/learning/c14h_train_A_corefactor.py \
  --branch A \
  --budget "$BUDGET" \
  --steps 10000 \
  --seed 12345 \
  --core-scale 1.0
