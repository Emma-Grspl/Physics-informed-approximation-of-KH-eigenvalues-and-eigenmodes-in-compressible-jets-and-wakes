#!/bin/bash
#SBATCH --job-name=C14G_MW
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C14G_MW_%A_%a.out
#SBATCH --error=results/logs/C14G_MW_%A_%a.err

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
        MODE_WEIGHT="1.0"
        ;;

    1)
        MODE_WEIGHT="2.0"
        ;;

    2)
        MODE_WEIGHT="5.0"
        ;;

    *)
        echo "Invalid task ID: $SLURM_ARRAY_TASK_ID"
        exit 2
        ;;

esac

echo "========================================"
echo "C14g A48 modal-weight diagnostic"
echo "mode weight = $MODE_WEIGHT"
echo "========================================"

python \
  code/scripts/learning/c14g_train_modal_weight_ablation.py \
  --branch A \
  --budget 48 \
  --steps 10000 \
  --seed 12345 \
  --mode-weight "$MODE_WEIGHT"
