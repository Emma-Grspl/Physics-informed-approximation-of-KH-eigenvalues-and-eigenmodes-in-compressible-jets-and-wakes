#!/bin/bash
# Source from individual Slurm scripts. Never run this to submit jobs.
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
cd "$WORK/Part_III"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
