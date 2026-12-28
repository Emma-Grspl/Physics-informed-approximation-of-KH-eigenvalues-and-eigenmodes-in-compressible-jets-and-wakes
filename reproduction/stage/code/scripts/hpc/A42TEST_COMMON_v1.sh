#!/bin/bash
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
cd "$WORK/Part_III"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
