#!/bin/bash
#SBATCH --job-name=C14I_COREM
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C14I_COREM_%A_%a.out
#SBATCH --error=results/logs/C14I_COREM_%A_%a.err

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
        CORE_SCALE="1.0"
        ;;

    1)
        CORE_SCALE="2.0"
        ;;

    *)
        echo "Invalid task ID"
        exit 2
        ;;
esac

python \
  code/scripts/learning/c14i_audit_A_corefactor.py \
  --branch A \
  --budget 48 \
  --seed 12345 \
  --steps 10000 \
  --core-scale "$CORE_SCALE"
