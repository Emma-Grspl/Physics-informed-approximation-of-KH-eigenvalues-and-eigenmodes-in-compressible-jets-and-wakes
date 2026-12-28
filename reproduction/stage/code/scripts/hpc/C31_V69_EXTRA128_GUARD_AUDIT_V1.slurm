#!/bin/bash
#SBATCH --job-name=C31V69AUDIT
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00

set -euo pipefail

METHOD="${1:?guard or protected required}"

case "$METHOD" in
    guard|protected) ;;
    *) exit 2 ;;
esac

cd "$SLURM_SUBMIT_DIR"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

exec python -B \
    code/scripts/analysis/c31_v69_extra128_guard_audit_v1.py \
    pilot --method "$METHOD"
