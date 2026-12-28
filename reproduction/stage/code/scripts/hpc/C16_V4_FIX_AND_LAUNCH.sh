#!/bin/bash

set -u
set -o pipefail

ROOT="$WORK/Part_III"

cd "$ROOT" || exit 1

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

SRC_ASSETS="$ROOT/assets/anchors/C16_full_domain"
V4_ASSETS="$ROOT/assets/anchors/C16_v4_full_domain"
V4_RESULTS="$ROOT/results/learning/global_pinn/C16_v4_full_domain_results"

mkdir -p \
    "$V4_ASSETS" \
    "$V4_RESULTS" \
    "$ROOT/results/logs"

# Old V3 array can never run.
scancel 730214 2>/dev/null || true


echo "================================================================"
echo "1) BUILD CLEAN FULL-DOMAIN FILES WITH FROZEN C12d SCHEMA"
echo "================================================================"

python - <<'PY'
from pathlib import Path
import pandas as pd

ROOT = Path(".")

SRC = (
    ROOT
    / "assets/anchors/C16_full_domain"
)

DST = (
    ROOT
    / "assets/anchors/C16_v4_full_domain"
)

C12D = (
    ROOT
    / "assets/anchors/C12d"
)

DST.mkdir(
    parents=True,
    exist_ok=True,
)

specs = {
    "A": {
        "budget": 30,
        "expected": 3809,
        "source":
            SRC / "C12D_EVAL_A_N030.csv",
        "template":
            C12D / "C12D_EVAL_A_N032.csv",
    },

    "B": {
        "budget": 9,
        "expected": 5403,
        "source":
            SRC / "C12D_EVAL_B_N009.csv",
        "template":
            C12D / "C12D_EVAL_B_N016.csv",
    },
}

REGION_COLS = {
    "diagnostic_complexity_score",
    "near_sonic",
    "low_alpha",
    "support_boundary",
    "top5_complexity",
}


for branch, cfg in specs.items():

    src = cfg["source"]
    template = cfg["template"]

    if not src.exists():
        raise FileNotFoundError(src)

    if not template.exists():
        raise FileNotFoundError(template)

    full = pd.read_csv(
        src,
        low_memory=False,
    )

    template_cols = list(
        pd.read_csv(
            template,
            nrows=0,
        ).columns
    )

    print()
    print("=" * 100)
    print(f"BRANCH {branch}")
    print("=" * 100)

    print(
        f"source rows     = {len(full)}"
    )

    print(
        f"template        = {template}"
    )

    print(
        f"template cols   = {len(template_cols)}"
    )

    expected = cfg["expected"]

    if len(full) != expected:
        raise RuntimeError(
            f"{branch}: expected {expected} rows, "
            f"got {len(full)}"
        )

    missing = [
        c
        for c in template_cols
        if c not in full.columns
    ]

    if missing:
        raise RuntimeError(
            f"{branch}: full-domain source lacks "
            f"template columns: {missing}"
        )

    # Critical operation:
    # retain EXACTLY the same columns as a validated
    # C12d holdout evaluation file.
    clean = (
        full.loc[
            :,
            template_cols,
        ]
        .copy()
    )

    if list(clean.columns) != template_cols:
        raise RuntimeError(
            f"{branch}: schema mismatch"
        )

    duplicate_regions = (
        REGION_COLS
        & set(clean.columns)
    )

    if duplicate_regions:
        raise RuntimeError(
            f"{branch}: region columns still present "
            f"before C12a merge: "
            f"{sorted(duplicate_regions)}"
        )

    if "global_index" not in clean.columns:
        raise RuntimeError(
            f"{branch}: global_index missing"
        )

    clean["global_index"] = (
        clean["global_index"]
        .astype(int)
    )

    if clean[
        "global_index"
    ].duplicated().any():
        raise RuntimeError(
            f"{branch}: duplicate global_index"
        )

    if clean[
        "global_index"
    ].nunique() != expected:
        raise RuntimeError(
            f"{branch}: expected {expected} unique gids"
        )

    budget = cfg["budget"]

    target = (
        DST
        / (
            f"C12D_EVAL_{branch}_"
            f"N{budget:03d}.csv"
        )
    )

    clean.to_csv(
        target,
        index=False,
    )

    # Re-read disk version.
    check = pd.read_csv(
        target,
        low_memory=False,
    )

    if len(check) != expected:
        raise RuntimeError(
            f"{target}: wrong row count"
        )

    if list(check.columns) != template_cols:
        raise RuntimeError(
            f"{target}: written schema changed"
        )

    duplicate_regions = (
        REGION_COLS
        & set(check.columns)
    )

    if duplicate_regions:
        raise RuntimeError(
            f"{target}: forbidden region columns "
            f"{sorted(duplicate_regions)}"
        )

    print(
        f"output rows     = {len(check)}"
    )

    print(
        f"output columns  = {len(check.columns)}"
    )

    print(
        "regional cols   = ABSENT (correct)"
    )

    print(
        f"written         = {target}"
    )

    print(
        "schema          = EXACT C12d MATCH"
    )


print()
print("=" * 100)
print("C16 V4 CLEAN FULL-DOMAIN DATASETS: PASS")
print("=" * 100)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo
    echo "STOP: V4 dataset construction failed."
    echo "NO JOB SUBMITTED."
    exit 1
fi


echo
echo "================================================================"
echo "2) SIMULATE THE C12a REGION MERGE LOCALLY"
echo "================================================================"

python - <<'PY'
from pathlib import Path
import pandas as pd

ROOT = Path(".")

REGION_FILE = (
    ROOT
    / "results/learning/anchor_design"
    / "C12a/C12A_NODE_COMPLEXITY.csv"
)

if not REGION_FILE.exists():
    raise FileNotFoundError(
        REGION_FILE
    )

regions = pd.read_csv(
    REGION_FILE,
    low_memory=False,
)

required = [
    "global_index",
    "diagnostic_complexity_score",
    "near_sonic",
    "low_alpha",
    "support_boundary",
    "top5_complexity",
]

for c in required:
    if c not in regions.columns:
        raise RuntimeError(
            f"C12a region source missing {c}"
        )


for branch, budget, expected in [
    ("A", 30, 3809),
    ("B", 9, 5403),
]:

    p = (
        ROOT
        / "assets/anchors/C16_v4_full_domain"
        / f"C12D_EVAL_{branch}_N{budget:03d}.csv"
    )

    df = pd.read_csv(
        p,
        low_memory=False,
    )

    r = regions.copy()

    if "branch" in r.columns:
        r = r[
            r["branch"].astype(str)
            == branch
        ].copy()

    use = [
        c
        for c in required
        if c in r.columns
    ]

    merged = df.merge(
        r[use],
        on="global_index",
        how="left",
        validate="one_to_one",
    )

    if len(merged) != expected:
        raise RuntimeError(
            f"{branch}: merge changed row count"
        )

    for c in required[1:]:

        if c not in merged.columns:
            raise RuntimeError(
                f"{branch}: {c} absent after merge"
            )

        if (
            f"{c}_x" in merged.columns
            or f"{c}_y" in merged.columns
        ):
            raise RuntimeError(
                f"{branch}: suffix collision remains for {c}"
            )

        if merged[c].isna().any():
            raise RuntimeError(
                f"{branch}: NaN in merged {c}"
            )

    print(
        f"{branch}: simulated region merge "
        f"PASS — n={len(merged)}"
    )


print()
print(
    "C12a MERGE SIMULATION: PASS"
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo
    echo "STOP: C12a merge simulation failed."
    echo "NO JOB SUBMITTED."
    exit 1
fi


echo
echo "================================================================"
echo "3) CREATE ISOLATED V4 IMPLEMENTATION"
echo "================================================================"

python - <<'PY'
from pathlib import Path

src = Path(
    "code/scripts/learning/"
    "c16_full_domain_audit_impl.py"
)

dst = Path(
    "code/scripts/learning/"
    "c16_v4_full_domain_audit_impl.py"
)

if not src.exists():
    raise FileNotFoundError(src)

s = src.read_text()

# Keep C16 staged checkpoints unchanged.
# Only isolate output files from previous failed attempts.
s = s.replace(
    "C16_full_domain_results",
    "C16_v4_full_domain_results",
)

dst.write_text(s)

print(
    "created:",
    dst,
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: V4 implementation creation failed."
    exit 1
fi


echo
echo "================================================================"
echo "4) CREATE V4 WRAPPER — FULL DOMAIN + A CORE_SCALE=1"
echo "================================================================"

cat > code/scripts/learning/c16_v4_full_domain_audit.py <<'PY'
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
    / "c16_v4_full_domain_audit_impl.py"
)

FULLDIR = (
    ROOT
    / "assets/anchors/C16_v4_full_domain"
)


# ============================================================
# Frozen A architecture
# ============================================================

sig = inspect.signature(
    GlobalKHPINNACoreFactor.__init__
)

if "core_scale" not in sig.parameters:
    raise RuntimeError(
        "GlobalKHPINNACoreFactor does not expose "
        f"core_scale; signature={sig}"
    )

OriginalGlobalKHPINN = (
    base_model.GlobalKHPINN
)


def C16V4GlobalKHPINN(
    *args,
    **kwargs,
):

    branch = kwargs.get(
        "branch",
        args[0] if args else None,
    )

    if str(branch).upper() == "A":

        kw = dict(
            kwargs
        )

        kw["core_scale"] = 1.0

        print(
            "[C16 V4 MODEL] "
            "A core_scale=1.0",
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
# Full-domain evaluation redirect
# ============================================================

_original_read_csv = pd.read_csv


def c16_v4_read_csv(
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

            expected = mapping[
                name
            ]

            if len(df) != expected:
                raise RuntimeError(
                    f"{target}: expected "
                    f"{expected}, got {len(df)}"
                )

            print(
                "[C16 V4 FULL DOMAIN]",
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


pd.read_csv = (
    c16_v4_read_csv
)

base_model.GlobalKHPINN = (
    C16V4GlobalKHPINN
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
    code/scripts/learning/c16_v4_full_domain_audit_impl.py \
    code/scripts/learning/c16_v4_full_domain_audit.py

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: V4 Python compile failed."
    exit 1
fi

echo "V4 Python compile: PASS"


echo
echo "================================================================"
echo "5) CREATE GUARDED PREFLIGHT"
echo "================================================================"

cat > code/scripts/hpc/C16_PREFLIGHT_V4.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C16_PREF_V4
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C16_PREF_V4_%A_%a.out
#SBATCH --error=results/logs/C16_PREF_V4_%A_%a.err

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

TMP="results/learning/global_pinn/C16_v4_full_domain_results/C16_PREF_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt"

echo "============================================================"
echo "C16 PREFLIGHT V4"
echo "branch     = $BRANCH"
echo "budget     = $BUDGET"
echo "seed       = $SEED"
echo "expected n = $EXPECTED_N"
echo "============================================================"

python \
    code/scripts/learning/c16_v4_full_domain_audit.py \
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

expected = int(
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
        "GLOBAL table absent"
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
        "GLOBAL table malformed"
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

pmean = float(
    d["p_rel_l2_mean"]
)

p95 = float(
    d["p_rel_l2_p95"]
)

overlap = float(
    d["overlap_min"]
)

cr = float(
    d["cr_mae"]
)

ci = float(
    d["ci_mae"]
)


if n != expected:
    raise RuntimeError(
        f"NOT FULL DOMAIN: "
        f"expected {expected}, got {n}"
    )


# These are only corruption/wrong-model guards.
# They are NOT scientific acceptance thresholds.

if branch == "A":

    if pmean >= 0.10:
        raise RuntimeError(
            f"A mode clearly inconsistent: "
            f"mean={pmean}"
        )

    if p95 >= 0.20:
        raise RuntimeError(
            f"A mode P95 clearly inconsistent: "
            f"{p95}"
        )

    if overlap <= 0.90:
        raise RuntimeError(
            f"A overlap clearly inconsistent: "
            f"{overlap}"
        )

elif branch == "B":

    if pmean >= 0.20:
        raise RuntimeError(
            f"B mode clearly inconsistent: "
            f"mean={pmean}"
        )

    if p95 >= 0.30:
        raise RuntimeError(
            f"B mode P95 clearly inconsistent: "
            f"{p95}"
        )

    if overlap <= 0.90:
        raise RuntimeError(
            f"B overlap clearly inconsistent: "
            f"{overlap}"
        )


print()
print(
    "========================================"
)
print(
    "C16 V4 PREFLIGHT SANITY: PASS"
)
print(
    "========================================"
)

print(
    f"branch={branch}"
)

print(
    f"n_eval={n}"
)

print(
    f"cr_mae={cr:.8e}"
)

print(
    f"ci_mae={ci:.8e}"
)

print(
    f"p_mean={pmean:.8e}"
)

print(
    f"p95={p95:.8e}"
)

print(
    f"overlap_min={overlap:.8e}"
)
PY
SLURM


echo
echo "================================================================"
echo "6) CREATE FINAL ×3 ARRAY"
echo "================================================================"

cat > code/scripts/hpc/C16_FULL_DOMAIN_X3_V4.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C16_FULL_V4
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-5
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C16_FULL_V4_%A_%a.out
#SBATCH --error=results/logs/C16_FULL_V4_%A_%a.err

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
echo "C16 FINAL FULL DOMAIN ×3 — V4"
echo "task   = $TASK"
echo "branch = $BRANCH"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
    code/scripts/learning/c16_v4_full_domain_audit.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000
SLURM


bash -n \
    code/scripts/hpc/C16_PREFLIGHT_V4.slurm

RC1=$?

bash -n \
    code/scripts/hpc/C16_FULL_DOMAIN_X3_V4.slurm

RC2=$?

if [ "$RC1" -ne 0 ] || \
   [ "$RC2" -ne 0 ]; then

    echo "STOP: Slurm syntax failure."
    exit 1
fi


echo
echo "================================================================"
echo "7) SUBMIT PREFLIGHT"
echo "================================================================"

RAW_PREF=$(
    sbatch \
        --parsable \
        code/scripts/hpc/C16_PREFLIGHT_V4.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: preflight submission failure."
    exit 1
fi

PREF="${RAW_PREF%%;*}"

echo "PREFLIGHT=$PREF"


echo
echo "================================================================"
echo "8) SUBMIT FINAL ×3 ARRAY WITH AFTEROK"
echo "================================================================"

RAW_FULL=$(
    sbatch \
        --parsable \
        --dependency="afterok:${PREF}" \
        code/scripts/hpc/C16_FULL_DOMAIN_X3_V4.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: final array submission failure."
    exit 1
fi

FULL="${RAW_FULL%%;*}"

echo "FULL=$FULL"

cat > \
results/learning/global_pinn/C16_v4_full_domain_results/C16_JOB_IDS_V4.env <<EOF
export C16_PREF_JOBID="$PREF"
export C16_FULL_JOBID="$FULL"
EOF


echo
echo "================================================================"
echo "C16 V4 SUBMITTED"
echo "================================================================"

cat \
    results/learning/global_pinn/C16_v4_full_domain_results/C16_JOB_IDS_V4.env

echo

squeue \
    -j "$PREF,$FULL" \
    -o "%.18i %.18j %.2t %.10M %.6D %R"

exit 0
