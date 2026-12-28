#!/bin/bash
#SBATCH --job-name=C31V30_SMOKE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=results/analysis/C31_V30_A42_REPEATABILITY_EVAL_V1/logs/SMOKE_%A_%a.out
#SBATCH --error=results/analysis/C31_V30_A42_REPEATABILITY_EVAL_V1/logs/SMOKE_%A_%a.err
#SBATCH --array=0-2%2
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:$PWD/code/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
REP=$((SLURM_ARRAY_TASK_ID+1))
export C31_V30_REP="$REP"
echo "V30 STAGE="SMOKE "REP=$REP SEED=12345 NODE=$(hostname) JOB=$SLURM_JOB_ID"
python -B - <<'PYPRINT'
import torch,platform,sys
print('PYTHON',sys.version,'TORCH',torch.__version__,'CUDA',torch.version.cuda,'DEVICE',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',flush=True)
PYPRINT

python -B code/scripts/learning/c31_v30_joint_train.py --steps 2
python -B code/scripts/analysis/c31_v30_policy.py --joint --smoke --rep "$REP"
echo "V30 SMOKE PASS rep=$REP"
