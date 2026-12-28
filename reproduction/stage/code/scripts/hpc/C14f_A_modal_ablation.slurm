#!/bin/bash
#SBATCH --job-name=C14F_AMOD
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C14F_AMOD_%A_%a.out
#SBATCH --error=results/logs/C14F_AMOD_%A_%a.err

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
        SPATIAL="dual"
        MODAL="uniform"
        ;;

    1)
        SPATIAL="global"
        MODAL="central"
        ;;

    2)
        SPATIAL="dual"
        MODAL="central"
        ;;

    *)
        echo "Invalid task ID"
        exit 2
        ;;

esac

echo "========================================"
echo "A48 modal ablation"
echo "spatial = $SPATIAL"
echo "modal   = $MODAL"
echo "========================================"

python \
  code/scripts/learning/c14f_train_modal_ablation.py \
  --branch A \
  --budget 48 \
  --steps 10000 \
  --seed 12345 \
  --spatial-features "$SPATIAL" \
  --modal-sampling "$MODAL"
