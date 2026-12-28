#!/bin/bash

set -u
set -o pipefail

ROOT="$WORK/Part_III"
cd "$ROOT" || exit 1

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

ASSETS="$ROOT/assets/anchors/C16_v4_full_domain"
RESULTS="$ROOT/results/learning/global_pinn/C16_v5_full_domain_results"
CKPTS="$ROOT/results/learning/global_pinn/C16_checkpoints"

mkdir -p \
    "$RESULTS" \
    "$ROOT/results/logs"

echo "================================================================"
echo "1) VERIFY THE ACTUAL INPUTS"
echo "================================================================"

python - <<'PY'
from pathlib import Path
import pandas as pd

root = Path(".")

specs = [
    (
        "A",
        30,
        3809,
        root / "assets/anchors/C16_v4_full_domain/C12D_EVAL_A_N030.csv",
    ),
    (
        "B",
        9,
        5403,
        root / "assets/anchors/C16_v4_full_domain/C12D_EVAL_B_N009.csv",
    ),
]

for branch, budget, expected, p in specs:

    if not p.exists():
        raise FileNotFoundError(p)

    df = pd.read_csv(
        p,
        low_memory=False,
    )

    if len(df) != expected:
        raise RuntimeError(
            f"{branch}: expected {expected}, got {len(df)}"
        )

    if df["global_index"].nunique() != expected:
        raise RuntimeError(
            f"{branch}: global_index is not unique"
        )

    forbidden = {
        "diagnostic_complexity_score",
        "near_sonic",
        "low_alpha",
        "support_boundary",
        "top5_complexity",
    } & set(df.columns)

    if forbidden:
        raise RuntimeError(
            f"{branch}: columns that must be added "
            f"by load_regions() are already present: "
            f"{sorted(forbidden)}"
        )

    print(
        f"{branch}: n={len(df)}, "
        f"columns={len(df.columns)}, "
        "schema=PASS"
    )


for branch, budget in [
    ("A", 30),
    ("B", 9),
]:
    for seed in [
        12345,
        23456,
        34567,
    ]:

        p = (
            root
            / "results/learning/global_pinn/C16_checkpoints"
            / f"{branch}_N{budget:03d}_seed{seed}_steps10000"
            / "checkpoint.pt"
        )

        if not p.exists():
            raise FileNotFoundError(p)

        print(
            f"checkpoint "
            f"{branch}{budget} seed={seed}: PASS"
        )


print()
print("INPUT VALIDATION: PASS")
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: input validation failed."
    exit 1
fi


echo
echo "================================================================"
echo "2) CREATE FRESH V5 AUDITOR IMPLEMENTATION"
echo "================================================================"

python - <<'PY'
from pathlib import Path

src = Path(
    "code/scripts/learning/"
    "c15d_audit_B_fine_budget.py"
)

dst = Path(
    "code/scripts/learning/"
    "c16_v5_audit_impl.py"
)

if not src.exists():
    raise FileNotFoundError(src)

s = src.read_text()

# Checkpoints already staged under these canonical C16 names.
s = s.replace(
    "C15a",
    "C16_checkpoints",
)

# Isolate all generated outputs.
s = s.replace(
    "C15b",
    "C16_v5_full_domain_results",
)

dst.write_text(s)

print(
    "created:",
    dst,
)

print(
    "implementation compile source: PASS"
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: auditor creation failed."
    exit 1
fi


echo
echo "================================================================"
echo "3) CREATE MINIMAL WRAPPER"
echo "================================================================"

cat > code/scripts/learning/c16_v5_full_domain_audit.py <<'PY'
#!/usr/bin/env python3

from pathlib import Path
import runpy
import sys

import pandas as pd

import code.models.global_kh_pinn as base_model

from code.models.global_kh_pinn_A_corefactor import (
    GlobalKHPINNACoreFactor,
)


ROOT = Path(
    __file__
).resolve().parents[3]

TARGET = (
    ROOT
    / "code/scripts/learning"
    / "c16_v5_audit_impl.py"
)

FULL = (
    ROOT
    / "assets/anchors/C16_v4_full_domain"
)


# ============================================================
# EXACT FINAL MODEL ARCHITECTURES
# ============================================================

OriginalGlobalKHPINN = (
    base_model.GlobalKHPINN
)


def FinalGlobalKHPINN(
    *args,
    **kwargs,
):

    branch = kwargs.get(
        "branch",
        args[0] if args else None,
    )

    if str(branch).upper() == "A":

        kw = dict(kwargs)

        kw["core_scale"] = 1.0

        print(
            "[C16 FINAL MODEL] "
            "A / core_scale=1.0",
            flush=True,
        )

        return GlobalKHPINNACoreFactor(
            *args,
            **kw,
        )

    print(
        "[C16 FINAL MODEL] "
        "B / standard GlobalKHPINN",
        flush=True,
    )

    return OriginalGlobalKHPINN(
        *args,
        **kwargs,
    )


base_model.GlobalKHPINN = (
    FinalGlobalKHPINN
)


# ============================================================
# REDIRECT ONLY THE TWO EVALUATION CSVs.
#
# Everything else, including C12a/load_regions(), is read
# normally by the original validated auditor.
# ============================================================

_original_read_csv = pd.read_csv


def final_read_csv(
    path,
    *args,
    **kwargs,
):

    if isinstance(
        path,
        (str, Path),
    ):

        p = Path(path)
        name = p.name

        mapping = {
            "C12D_EVAL_A_N030.csv":
                3809,

            "C12D_EVAL_B_N009.csv":
                5403,
        }

        if name in mapping:

            target = (
                FULL
                / name
            )

            if not target.exists():
                raise FileNotFoundError(
                    target
                )

            df = _original_read_csv(
                target,
                *args,
                **kwargs,
            )

            expected = mapping[
                name
            ]

            if len(df) != expected:
                raise RuntimeError(
                    f"{target}: expected "
                    f"{expected}, got {len(df)}"
                )

            print(
                "[C16 FINAL FULL DOMAIN]",
                target,
                f"n={len(df)}",
                flush=True,
            )

            return df

    return _original_read_csv(
        path,
        *args,
        **kwargs,
    )


pd.read_csv = final_read_csv


if not TARGET.exists():
    raise FileNotFoundError(
        TARGET
    )

sys.argv[0] = str(
    TARGET
)

runpy.run_path(
    str(TARGET),
    run_name="__main__",
)
PY


python -m py_compile \
    code/scripts/learning/c16_v5_audit_impl.py \
    code/scripts/learning/c16_v5_full_domain_audit.py

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: Python compile failed."
    exit 1
fi

echo "Python compile: PASS"


echo
echo "================================================================"
echo "4) CREATE TRUE PREFLIGHT A+B"
echo "================================================================"

cat > code/scripts/hpc/C16_FINAL_PREF.slurm <<'SLURM'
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
SLURM


echo
echo "================================================================"
echo "5) CREATE FINAL 6-RUN ARRAY"
echo "================================================================"

cat > code/scripts/hpc/C16_FINAL_X3.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C16_FINAL
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-5
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C16_FINAL_%A_%a.out
#SBATCH --error=results/logs/C16_FINAL_%A_%a.err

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

SEEDS=(
    12345
    23456
    34567
)

TASK="$SLURM_ARRAY_TASK_ID"

if [ "$TASK" -lt 3 ]; then

    BRANCH=A
    BUDGET=30
    SEED="${SEEDS[$TASK]}"

else

    BRANCH=B
    BUDGET=9
    IDX=$(( TASK - 3 ))
    SEED="${SEEDS[$IDX]}"

fi

echo "============================================================"
echo "C16 FINAL FULL-DOMAIN VALIDATION"
echo "task   = $TASK"
echo "branch = $BRANCH"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
    code/scripts/learning/c16_v5_full_domain_audit.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000
SLURM


bash -n \
    code/scripts/hpc/C16_FINAL_PREF.slurm

RC1=$?

bash -n \
    code/scripts/hpc/C16_FINAL_X3.slurm

RC2=$?

if [ "$RC1" -ne 0 ] || [ "$RC2" -ne 0 ]; then
    echo "STOP: Slurm syntax check failed."
    exit 1
fi


echo
echo "================================================================"
echo "6) SUBMIT PREFLIGHT"
echo "================================================================"

RAW_PREF=$(
    sbatch \
        --parsable \
        code/scripts/hpc/C16_FINAL_PREF.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: preflight sbatch failed."
    exit 1
fi

PREF="${RAW_PREF%%;*}"

echo "PREFLIGHT=$PREF"


echo
echo "================================================================"
echo "7) SUBMIT FINAL ARRAY AFTER SUCCESSFUL PREFLIGHT"
echo "================================================================"

RAW_FINAL=$(
    sbatch \
        --parsable \
        --dependency="afterok:${PREF}" \
        code/scripts/hpc/C16_FINAL_X3.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: final sbatch failed."
    exit 1
fi

FINAL="${RAW_FINAL%%;*}"

cat > \
"$RESULTS/C16_FINAL_JOB_IDS.env" <<EOF
export C16_PREF_JOBID="$PREF"
export C16_FINAL_JOBID="$FINAL"
EOF

echo
echo "PREFLIGHT = $PREF"
echo "FINAL     = $FINAL"

echo

squeue \
    -j "$PREF,$FINAL" \
    -o "%.18i %.18j %.2t %.10M %.6D %R"

exit 0
