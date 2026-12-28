#!/bin/bash
#SBATCH --job-name=C31Q12
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --open-mode=append
#SBATCH --output=results/analysis/C31_independent4000_COMPACT_v1/slurm_logs/%x_%A.out
#SBATCH --error=results/analysis/C31_independent4000_COMPACT_v1/slurm_logs/%x_%A.err
set -euo pipefail
cd "$WORK/Part_III"
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${C31_JOB_KIND:?Missing C31_JOB_KIND}"
: "${C31_OFFSET:?Missing C31_OFFSET}"
SAMPLE_ID=$((C31_OFFSET + SLURM_ARRAY_TASK_ID))
if (( SAMPLE_ID < 0 || SAMPLE_ID >= 4000 )); then
  echo "Invalid sample id $SAMPLE_ID" >&2; exit 2
fi
echo "C31 COMPACT BEGIN $C31_JOB_KIND $SAMPLE_ID task=$SLURM_ARRAY_TASK_ID"
case "$C31_JOB_KIND" in
  oracle) python -B code/scripts/analysis/c31_indep4000_oracle_compact_v1.py --sample-id "$SAMPLE_ID";;
  benchmark) python -B code/scripts/analysis/c31_indep4000_run_compact_v1.py --sample-id "$SAMPLE_ID";;
  score) python -B code/scripts/analysis/c31_indep4000_score_compact_v1.py --sample-id "$SAMPLE_ID";;
  *) echo "Unknown C31_JOB_KIND" >&2; exit 2;;
esac
echo "C31 COMPACT COMPLETE $C31_JOB_KIND $SAMPLE_ID"
