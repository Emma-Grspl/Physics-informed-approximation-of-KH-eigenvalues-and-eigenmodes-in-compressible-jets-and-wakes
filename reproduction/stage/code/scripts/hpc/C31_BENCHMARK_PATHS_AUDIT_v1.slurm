#!/bin/bash
#SBATCH --job-name=C31_PATH_AUDIT
#SBATCH --partition=cpu_p1
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=C31_PATH_AUDIT_%j.out
#SBATCH --error=C31_PATH_AUDIT_%j.err
set -euo pipefail
cd "$WORK/Part_III"
python3 code/scripts/analysis/c31_benchmark_paths_audit_v1.py
