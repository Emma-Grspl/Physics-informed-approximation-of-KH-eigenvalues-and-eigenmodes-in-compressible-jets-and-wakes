#!/bin/bash
#SBATCH --job-name=C31V9
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=results/analysis/C31_independent4000_v9/slurm_logs/%x_%A_%a.out
#SBATCH --error=results/analysis/C31_independent4000_v9/slurm_logs/%x_%A_%a.err
set -euo pipefail
cd "$WORK/Part_III"
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${C31_JOB_KIND:?MISSING C31_JOB_KIND}"
: "${C31_OFFSET:?MISSING C31_OFFSET}"
if [[ "$C31_JOB_KIND" == "smoke_oracle" || "$C31_JOB_KIND" == "smoke_benchmark" || "$C31_JOB_KIND" == "smoke_score" ]]; then
  IDS=(0 500 1000 1500 2000 2500 3000 3500)
  SAMPLE_ID=${IDS[$SLURM_ARRAY_TASK_ID]}
else
  SAMPLE_ID=$(( C31_OFFSET + SLURM_ARRAY_TASK_ID ))
fi
if (( SAMPLE_ID < 0 || SAMPLE_ID >= 4000 )); then
  echo "Invalid sample id $SAMPLE_ID" >&2
  exit 2
fi
case "$C31_JOB_KIND" in
  smoke_oracle|oracle)
    python -B code/scripts/analysis/c31_indep4000_oracle_v9.py --sample-id "$SAMPLE_ID"
    ;;
  smoke_benchmark|benchmark)
    python -B code/scripts/analysis/c31_indep4000_run_v9.py --sample-id "$SAMPLE_ID"
    ;;
  smoke_score|score)
    python -B code/scripts/analysis/c31_indep4000_score_v9.py --sample-id "$SAMPLE_ID"
    ;;
  *)
    echo "Invalid kind $C31_JOB_KIND" >&2
    exit 2
    ;;
esac
