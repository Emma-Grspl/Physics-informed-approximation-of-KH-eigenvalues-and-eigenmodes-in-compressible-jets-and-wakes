#!/bin/bash
#SBATCH --job-name=C37_B0_TRAIN
#SBATCH --partition=gpu_p13
#SBATCH --account=fdb@v100
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00

set -euo pipefail

ARM="${1:?}"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

unset PYTHONPATH

cd "$WORK/Part_III"

NAME="C37_B0_SCRATCH_CURRICULUM_V1"

SCRIPT="code/scripts/learning/c37_b0_scratch_curriculum_v1.py"

OUT="results/learning/global_pinn/$NAME"
LOG="results/analysis/${NAME}_LOGS"

sha256sum -c --quiet "$LOG/SOURCES.sha256"

SMOKE=$(mktemp -d "$SCRATCH/C37_${ARM}_SMOKE_XXXXXX")

echo "========== REAL DATA SMOKE TEST =========="

CUDA_VISIBLE_DEVICES="" \
python -u -B "$SCRIPT" \
    --mode train \
    --arm "$ARM" \
    --smoke \
    --out "$SMOKE/test"

python -B - "$SMOKE/test/MANIFEST.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    m = json.load(f)

assert m["status"] == "C37_B0_SMOKE_COMPLETE"

assert m["budget"] == {
    "spectral": 50,
    "modal": 50,
    "unique_coordinates": 50,
    "spectral_only": 0,
}

assert m["reference_test_labels_read"] is False
assert m["stages"][1]["preserved_exactly"] is True

p = m["phase_anchor_ids"]

assert len(p["PRE"]) == 21
assert len(p["JOINT"]) == 29
assert len(p["POLISH"]) == 29

assert set(p["PRE"]) < set(p["JOINT"])
assert set(p["JOINT"]) == set(p["POLISH"])

print("C37_SMOKE_PASS")

PY

echo "========== PRODUCTION TRAINING =========="

python -u -B "$SCRIPT" \
    --mode train \
    --arm "$ARM" \
    --out "$OUT/$ARM"

