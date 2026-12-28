#!/bin/bash
#SBATCH --job-name=C31V29_BREP
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=02:30:00
#SBATCH --array=0-2%2
#SBATCH --output=results/analysis/C31_V29_B34_REPEATABILITY_V1/logs/TRAIN_%A_%a.out
#SBATCH --error=results/analysis/C31_V29_B34_REPEATABILITY_V1/logs/TRAIN_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
REPS=(1 2 3)
REP=${REPS[$SLURM_ARRAY_TASK_ID]}
export C31_V29_REP="$REP"
OUT="results/learning/global_pinn/C31_V29_B34_REPEAT34567_V1/rep$(printf '%02d' "$REP")/B_N034_seed34567_steps10000"
if [ -e "$OUT" ]; then echo "STOP: pre-existing output $OUT"; exit 2; fi
python -B code/scripts/analysis/c31_v29_policy.py --verify
printf 'V29 REPEAT=%s seed=34567 new initialization, job=%s node=%s\n' "$REP" "$SLURM_JOB_ID" "$(hostname)"
python -B - <<'PY'
import torch
print('TRAIN_ENV', 'torch',torch.__version__, 'cuda',torch.version.cuda,
      'device',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA',flush=True)
assert torch.cuda.is_available(), 'GPU unavailable'
PY
python -m code.scripts.learning.c31_v29_c26_repeat_train \
  --branch B --budget 34 --seed 34567 --steps 10000
python -B code/scripts/analysis/c31_v29_policy.py --trained-rep "$REP"
echo "V29 TRAIN COMPLETE rep=$REP"
