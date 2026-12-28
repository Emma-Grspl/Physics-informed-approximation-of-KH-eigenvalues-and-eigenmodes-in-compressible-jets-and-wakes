#!/bin/bash
#SBATCH --job-name=P3WCTRL
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --open-mode=append

cd "$WORK/Part_III" || exit 2
module load pytorch-gpu/py3/2.1.1 || exit 2
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python -B code/scripts/analysis/c31_weekend_autopilot_v13.py --step
