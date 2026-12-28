#!/bin/bash

set -u
set -o pipefail

ROOT="$WORK/Part_III"
cd "$ROOT" || exit 1

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

# Old array can never run because one preflight failed.
scancel 729781 2>/dev/null || true

mkdir -p \
    results/logs \
    results/learning/global_pinn/C16_full_domain_results

echo "============================================================"
echo "1) STATIC INPUT CHECK"
echo "============================================================"

python - <<'PY'
from pathlib import Path
import pandas as pd

root = Path(".")

files = {
    "A": (
        root / "assets/anchors/C16_full_domain/C12D_EVAL_A_N030.csv",
        3809,
    ),
    "B": (
        root / "assets/anchors/C16_full_domain/C12D_EVAL_B_N009.csv",
        5403,
    ),
}

for branch, (p, expected) in files.items():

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

    if df["global_index"].duplicated().any():
        raise RuntimeError(
            f"{branch}: duplicated global_index"
        )

    print(
        f"{branch}: {len(df)} rows = PASS"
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
            f"checkpoint {branch}{budget} seed{seed}: PASS"
        )

print()
print("STATIC INPUT CHECK: PASS")
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: static input check failed."
    exit 1
fi


echo
echo "============================================================"
echo "2) CREATE V3 AUDIT WRAPPER"
echo "============================================================"

cat > code/scripts/learning/c16_full_domain_audit_v3.py <<'PY'
#!/usr/bin/env python3

from pathlib import Path
import inspect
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
    / "c16_full_domain_audit_impl.py"
)

FULLDIR = (
    ROOT
    / "assets/anchors/C16_full_domain"
)


# ============================================================
# A architecture: FORCE frozen core scale = 1.
# ============================================================

sig = inspect.signature(
    GlobalKHPINNACoreFactor.__init__
)

source = inspect.getsource(
    GlobalKHPINNACoreFactor
)

candidates = [
    "core_scale",
    "yc",
    "y_c",
    "core_y",
    "core_width",
]

CORE_PARAMETER = None

for name in candidates:

    if name in sig.parameters:
        CORE_PARAMETER = name
        break

if CORE_PARAMETER is None:

    for name in candidates:
        if name in source:
            CORE_PARAMETER = name
            break

if CORE_PARAMETER is None:
    raise RuntimeError(
        "Cannot identify A corefactor scale parameter.\n"
        f"signature={sig}"
    )

print(
    "[C16 V3] A corefactor parameter:",
    CORE_PARAMETER,
    "= 1.0",
    flush=True,
)


OriginalGlobalKHPINN = (
    base_model.GlobalKHPINN
)


def C16GlobalKHPINN(
    *args,
    **kwargs,
):

    branch = kwargs.get(
        "branch",
        None,
    )

    if branch is None and args:
        branch = args[0]

    if str(branch).upper() == "A":

        kw = dict(kwargs)

        # Remove any accidental alternative spellings.
        for name in candidates:
            if name != CORE_PARAMETER:
                kw.pop(
                    name,
                    None,
                )

        kw[CORE_PARAMETER] = 1.0

        print(
            "[C16 V3] constructing A with "
            f"{CORE_PARAMETER}=1.0",
            flush=True,
        )

        return GlobalKHPINNACoreFactor(
            *args,
            **kw,
        )

    return OriginalGlobalKHPINN(
        *args,
        **kwargs,
    )


# ============================================================
# FULL-DOMAIN CSV REDIRECT
#
# The inherited C15 auditor gets ANCHOR_DIR from the old
# training module, therefore simply replacing strings in the
# audit source was insufficient.
#
# Redirect only these exact two evaluation files.
# ============================================================

_original_read_csv = pd.read_csv


def c16_read_csv(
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
                FULLDIR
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

            expected = mapping[name]

            if len(df) != expected:
                raise RuntimeError(
                    f"{target}: expected "
                    f"{expected} rows, got {len(df)}"
                )

            print(
                "[C16 V3 FULL-DOMAIN REDIRECT]",
                p,
                "->",
                target,
                f"[n={len(df)}]",
                flush=True,
            )

            return df

    return _original_read_csv(
        path,
        *args,
        **kwargs,
    )


# Patch shared modules BEFORE executing the copied auditor.
pd.read_csv = c16_read_csv

base_model.GlobalKHPINN = (
    C16GlobalKHPINN
)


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
    code/scripts/learning/c16_full_domain_audit_v3.py

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: V3 wrapper compile failed."
    exit 1
fi

echo "V3 wrapper compile: PASS"


echo
echo "============================================================"
echo "3) CREATE GUARDED A+B PREFLIGHT"
echo "============================================================"

cat > code/scripts/hpc/C16_PREFLIGHT_V3.slurm <<'SLURM'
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
SLURM


echo
echo "============================================================"
echo "4) CREATE FINAL 6-RUN ARRAY"
echo "============================================================"

cat > code/scripts/hpc/C16_FULL_DOMAIN_X3_V3.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C16_FULL_V3
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-5
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C16_FULL_V3_%A_%a.out
#SBATCH --error=results/logs/C16_FULL_V3_%A_%a.err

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
echo "C16 FINAL FULL-DOMAIN ×3 — V3"
echo "task   = $TASK"
echo "branch = $BRANCH"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
    code/scripts/learning/c16_full_domain_audit_v3.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000
SLURM


bash -n \
    code/scripts/hpc/C16_PREFLIGHT_V3.slurm

RC1=$?

bash -n \
    code/scripts/hpc/C16_FULL_DOMAIN_X3_V3.slurm

RC2=$?

if [ "$RC1" -ne 0 ] || \
   [ "$RC2" -ne 0 ]; then

    echo "STOP: Slurm syntax failure."
    exit 1
fi


echo
echo "============================================================"
echo "5) SUBMIT GUARDED PREFLIGHT"
echo "============================================================"

RAW_PREF=$(
    sbatch \
        --parsable \
        code/scripts/hpc/C16_PREFLIGHT_V3.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: preflight submission failure."
    exit 1
fi

PREF="${RAW_PREF%%;*}"

echo "PREFLIGHT=$PREF"


echo
echo "============================================================"
echo "6) SUBMIT FINAL ARRAY WITH afterok"
echo "============================================================"

RAW_FULL=$(
    sbatch \
        --parsable \
        --dependency="afterok:${PREF}" \
        code/scripts/hpc/C16_FULL_DOMAIN_X3_V3.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: final-array submission failure."
    exit 1
fi

FULL="${RAW_FULL%%;*}"

echo "FULL=$FULL"

cat > \
results/learning/global_pinn/C16_full_domain_results/C16_JOB_IDS_V3.env <<EOF
export C16_PREF_JOBID="$PREF"
export C16_FULL_JOBID="$FULL"
EOF


echo
echo "============================================================"
echo "C16 V3 SUBMITTED"
echo "============================================================"

cat \
    results/learning/global_pinn/C16_full_domain_results/C16_JOB_IDS_V3.env

echo

squeue \
    -j "$PREF,$FULL" \
    -o "%.18i %.18j %.2t %.10M %.6D %R"

exit 0
