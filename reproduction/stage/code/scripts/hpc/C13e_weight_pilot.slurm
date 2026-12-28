#!/bin/bash
#SBATCH --job-name=C13E_PILOT
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C13E_PILOT_%A_%a.out
#SBATCH --error=results/logs/C13E_PILOT_%A_%a.err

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

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    BRANCH="A"
else
    BRANCH="B"
fi

python \
  code/scripts/learning/c13e_train_weight_pilot.py \
  --branch "$BRANCH" \
  --steps 2000 \
  --seed 12345
