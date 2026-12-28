#!/bin/bash
#SBATCH --job-name=C44_B_TRAIN
#SBATCH --partition=gpu_p13
#SBATCH --account=fdb@v100
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
set -euo pipefail
N="${1:?}"; SEED="${2:?}"
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
cd "$WORK/Part_III"
NAME=C44_B_STRICT_PHYSICS_SPECTRAL_V1
SCRIPT=code/scripts/learning/c44_b_strict_physics_spectral_v1.py
OUT="results/learning/global_pinn/$NAME"
LOG="results/analysis/${NAME}_LOGS"
TAG=$(printf 'N%03d_seed%s' "$N" "$SEED")
sha256sum -c --quiet "$LOG/SOURCES.sha256"
SMOKE=$(mktemp -d "$SCRATCH/C44_${TAG}_SMOKE_XXXXXX")
CUDA_VISIBLE_DEVICES="" python -u -B "$SCRIPT" --mode train --N "$N" --seed "$SEED" --smoke --out "$SMOKE/test"
python -B - "$SMOKE/test/MANIFEST.json" "$N" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]));n=int(sys.argv[2])
assert m['status']=='C44_SMOKE_COMPLETE'
assert m['budget']==dict(spectral=n,modal=n,unique_coordinates=n,spectral_only=0)
assert m['initialization']=='BOTH_EXPERTS_FROM_SCRATCH' and not m['historical_weights_loaded'] and not m['reference_test_labels_read'] and not m['holdout_used_for_optimizer']
assert len(set().union(*(set(ids) for st in m['stages'] for ids in st['phase_anchor_ids'].values())))==n
print('C44_REAL_DATA_SMOKE_PASS')
PY
python -u -B "$SCRIPT" --mode train --N "$N" --seed "$SEED" --out "$OUT/$TAG"
