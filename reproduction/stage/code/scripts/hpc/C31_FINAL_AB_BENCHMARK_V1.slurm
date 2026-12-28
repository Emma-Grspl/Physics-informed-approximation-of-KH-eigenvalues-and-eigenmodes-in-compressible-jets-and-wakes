#!/bin/bash
#SBATCH --job-name=C31_FINAL_AB
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=06:00:00
#SBATCH --output=results/analysis/C31_AB_FINAL_REF2000_3METHODS_V1_LOGS/%x_%A_%a.out
#SBATCH --error=results/analysis/C31_AB_FINAL_REF2000_3METHODS_V1_LOGS/%x_%A_%a.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

export PYTHONPATH="$PWD:$PWD/code/src${PYTHONPATH:+:$PYTHONPATH}"

SCRIPT="code/scripts/analysis/c31_final_ab_benchmark_v1.py"

LOG="results/analysis/C31_AB_FINAL_REF2000_3METHODS_V1_LOGS"

sha256sum -c --quiet "$LOG/SOURCES.sha256"

ACTION="${1:?Missing action}"

case "$ACTION" in

    freeze)
        python -B "$SCRIPT" freeze
        python -B "$SCRIPT" prepare
        ;;

    pilot)
        python -B "$SCRIPT" pilot \
            --task "$SLURM_ARRAY_TASK_ID"
        ;;

    pilot_check)
        python -B "$SCRIPT" pilot_check
        ;;

    chunk)
        python -B "$SCRIPT" chunk \
            --task "$SLURM_ARRAY_TASK_ID"
        ;;

    score)
        python -B "$SCRIPT" score
        ;;

    *)
        echo "Unknown action: $ACTION"
        exit 1
        ;;

esac

