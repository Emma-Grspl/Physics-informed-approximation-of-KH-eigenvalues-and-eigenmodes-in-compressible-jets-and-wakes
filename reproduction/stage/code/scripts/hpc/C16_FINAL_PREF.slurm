#!/bin/bash
#SBATCH --job-name=C16_F_PREF
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C16_F_PREF_%A_%a.out
#SBATCH --error=results/logs/C16_F_PREF_%A_%a.err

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
    EXPECTED=3809

else

    BRANCH=B
    BUDGET=9
    EXPECTED=5403

fi

SEED=12345

TMP="results/learning/global_pinn/C16_v5_full_domain_results/PREF_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt"

python \
    code/scripts/learning/c16_v5_full_domain_audit.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000 \
    | tee "$TMP"


# ============================================================
# Validate the ACTUAL output of the ACTUAL auditor.
# ============================================================

python - \
    "$TMP" \
    "$BRANCH" \
    "$EXPECTED" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
branch = sys.argv[2]
expected = int(sys.argv[3])

lines = path.read_text(
    errors="replace"
).splitlines()

pos = next(
    (
        i
        for i, x in enumerate(lines)
        if x.strip() == "GLOBAL"
    ),
    None,
)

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
        "Cannot parse GLOBAL result"
    )

if len(header) != len(values):
    raise RuntimeError(
        "Malformed GLOBAL table"
    )

d = dict(
    zip(
        header,
        values,
    )
)

n = int(
    d["n_eval"]
)

cr = float(
    d["cr_mae"]
)

ci = float(
    d["ci_mae"]
)

pmean = float(
    d["p_rel_l2_mean"]
)

p95 = float(
    d["p_rel_l2_p95"]
)

pmax = float(
    d["p_rel_l2_max"]
)

overlap = float(
    d["overlap_min"]
)


if n != expected:
    raise RuntimeError(
        f"NOT FULL DOMAIN: "
        f"{branch}: expected={expected}, got={n}"
    )


# Only corruption/wrong-model guards.
# NOT final scientific selection thresholds.

if branch == "A":

    if pmean > 0.10:
        raise RuntimeError(
            f"A modal reconstruction invalid: "
            f"mean={pmean}"
        )

    if p95 > 0.20:
        raise RuntimeError(
            f"A modal reconstruction invalid: "
            f"p95={p95}"
        )

    if overlap < 0.90:
        raise RuntimeError(
            f"A overlap invalid: {overlap}"
        )

else:

    if pmean > 0.20:
        raise RuntimeError(
            f"B modal reconstruction invalid: "
            f"mean={pmean}"
        )

    if p95 > 0.30:
        raise RuntimeError(
            f"B modal reconstruction invalid: "
            f"p95={p95}"
        )

    if overlap < 0.90:
        raise RuntimeError(
            f"B overlap invalid: {overlap}"
        )


print()
print(
    "=============================================="
)
print(
    "C16 FINAL PREFLIGHT: PASS"
)
print(
    "=============================================="
)

print(
    f"branch      = {branch}"
)

print(
    f"n_eval      = {n}"
)

print(
    f"cr_mae      = {cr:.8e}"
)

print(
    f"ci_mae      = {ci:.8e}"
)

print(
    f"p_mean      = {pmean:.8e}"
)

print(
    f"p95         = {p95:.8e}"
)

print(
    f"p_max       = {pmax:.8e}"
)

print(
    f"overlap_min = {overlap:.8e}"
)
PY
