#!/bin/bash
#SBATCH --job-name=P3CMPCT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00

cd "$WORK/Part_III" || exit 3
module load pytorch-gpu/py3/2.1.1 || exit 4
python -B code/scripts/analysis/c31_compact_snapshot_v1.py --project "$PWD" "$@"
