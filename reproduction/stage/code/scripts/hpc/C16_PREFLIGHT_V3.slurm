#!/bin/bash
#SBATCH --job-name=C16_PREF_V3
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C16_PREF_V3_%A_%a.out
#SBATCH --error=results/logs/C16_PREF_V3_%A_%a.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

export PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then

    BRANCH=A
    BUDGET=30
    EXPECTED_N=3809

else

    BRANCH=B
    BUDGET=9
    EXPECTED_N=5403

fi

SEED=12345

TMP="results/learning/global_pinn/C16_full_domain_results/C16_PREF_V3_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt"

echo "============================================================"
echo "C16 PREFLIGHT V3"
echo "branch     = $BRANCH"
echo "budget     = $BUDGET"
echo "seed       = $SEED"
echo "expected n = $EXPECTED_N"
echo "============================================================"

python \
    code/scripts/learning/c16_full_domain_audit_v3.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000 \
    | tee "$TMP"


python - \
    "$TMP" \
    "$BRANCH" \
    "$EXPECTED_N" <<'PY'
from pathlib import Path
import sys

path = Path(
    sys.argv[1]
)

branch = sys.argv[2]

expected_n = int(
    sys.argv[3]
)

lines = path.read_text(
    errors="replace"
).splitlines()

pos = None

for i, line in enumerate(lines):
    if line.strip() == "GLOBAL":
        pos = i
        break

if pos is None:
    raise RuntimeError(
        "GLOBAL section absent"
    )

header = None
values = None

for line in lines[pos + 1:]:

    s = line.strip()

    if not s:
        continue

    if set(s) == {"="}:
        continue

    if (
        header is None
        and s.startswith("branch ")
    ):
        header = s.split()
        continue

    if header is not None:
        values = s.split()
        break

if header is None or values is None:
    raise RuntimeError(
        "Cannot parse GLOBAL table"
    )

if len(header) != len(values):
    raise RuntimeError(
        "GLOBAL header/value mismatch"
    )

d = dict(
    zip(
        header,
        values,
    )
)

n_eval = int(
    d["n_eval"]
)

pmean = float(
    d["p_rel_l2_mean"]
)

p95 = float(
    d["p_rel_l2_p95"]
)

overlap = float(
    d["overlap_min"]
)

if n_eval != expected_n:
    raise RuntimeError(
        f"NOT FULL DOMAIN: "
        f"expected {expected_n}, got {n_eval}"
    )

# Structural sanity guards only.
# These are NOT final scientific acceptance thresholds.
if branch == "A":

    if pmean >= 0.10:
        raise RuntimeError(
            f"A modal reconstruction inconsistent: "
            f"mean={pmean}"
        )

    if p95 >= 0.20:
        raise RuntimeError(
            f"A modal P95 inconsistent: {p95}"
        )

    if overlap <= 0.90:
        raise RuntimeError(
            f"A overlap inconsistent: {overlap}"
        )

elif branch == "B":

    if pmean >= 0.20:
        raise RuntimeError(
            f"B modal reconstruction inconsistent: "
            f"mean={pmean}"
        )

    if p95 >= 0.30:
        raise RuntimeError(
            f"B modal P95 inconsistent: {p95}"
        )

    if overlap <= 0.90:
        raise RuntimeError(
            f"B overlap inconsistent: {overlap}"
        )

print()
print(
    "C16 V3 PREFLIGHT SANITY: PASS"
)

print(
    f"branch={branch} "
    f"n={n_eval} "
    f"pmean={pmean:.6e} "
    f"p95={p95:.6e} "
    f"overlap_min={overlap:.6e}"
)
PY
