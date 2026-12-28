#!/bin/bash

set -u
set -o pipefail

ROOT="$WORK/Part_III"

if ! cd "$ROOT"; then
    echo "ERROR: cannot enter $ROOT"
    exit 1
fi

mkdir -p \
    assets/anchors/C15_clean \
    results/logs \
    results/learning/global_pinn/C15_B08_15_campaign


echo "============================================================"
echo "1) REBUILD CLEAN C15 DATASETS FROM VALID C12d SCHEMA"
echo "============================================================"

python - <<'PY'
from pathlib import Path
import pandas as pd

ROOT = Path(".")
SRC = ROOT / "assets/anchors/C15"
DST = ROOT / "assets/anchors/C15_clean"
REF = ROOT / "assets/anchors/C12d"

DST.mkdir(
    parents=True,
    exist_ok=True,
)

templates = {}

for kind in ["ANCHORS", "EVAL"]:

    p = (
        REF
        / f"C12D_{kind}_B_N016.csv"
    )

    if not p.exists():
        raise FileNotFoundError(
            f"Missing valid B16 template: {p}"
        )

    cols = list(
        pd.read_csv(
            p,
            nrows=0,
        ).columns
    )

    templates[kind] = cols

    print()
    print(
        f"B16 {kind} TEMPLATE:"
    )
    print(
        f"  {p}"
    )
    print(
        f"  n_columns={len(cols)}"
    )
    print(
        "  diagnostic_complexity_score present =",
        "diagnostic_complexity_score" in cols,
    )


for N in range(8, 16):

    for kind in ["ANCHORS", "EVAL"]:

        src = (
            SRC
            / f"C12D_{kind}_B_N{N:03d}.csv"
        )

        dst = (
            DST
            / f"C12D_{kind}_B_N{N:03d}.csv"
        )

        if not src.exists():
            raise FileNotFoundError(
                f"Missing C15 source: {src}"
            )

        df = pd.read_csv(
            src,
            low_memory=False,
        )

        cols = templates[kind]

        missing = [
            c
            for c in cols
            if c not in df.columns
        ]

        if missing:
            raise RuntimeError(
                f"{src}: missing template columns "
                f"{missing}"
            )

        # CRITICAL:
        # Keep EXACTLY the schema expected by the valid
        # C12d/B16 audit pipeline.
        clean = df.loc[:, cols].copy()

        expected = (
            N
            if kind == "ANCHORS"
            else 5403 - N
        )

        if len(clean) != expected:
            raise RuntimeError(
                f"{src}: expected {expected} rows, "
                f"got {len(clean)}"
            )

        if "global_index" not in clean.columns:
            raise RuntimeError(
                f"{src}: global_index missing"
            )

        if clean[
            "global_index"
        ].duplicated().any():
            raise RuntimeError(
                f"{src}: duplicate global_index"
            )

        clean.to_csv(
            dst,
            index=False,
        )

        # Re-read what was actually written.
        check = pd.read_csv(
            dst,
            low_memory=False,
        )

        if list(check.columns) != cols:
            raise RuntimeError(
                f"{dst}: schema differs from B16 template"
            )

        if len(check) != expected:
            raise RuntimeError(
                f"{dst}: row count changed after write"
            )

        print(
            f"N={N:02d} "
            f"{kind:7s} "
            f"rows={len(check):4d} "
            f"schema=PASS"
        )


print()
print(
    "C15 CLEAN DATASETS: PASS"
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo
    echo "STOP: clean dataset construction failed."
    echo "NO SLURM JOB SUBMITTED."
    exit 1
fi


echo
echo "============================================================"
echo "2) CREATE MINIMAL REDIRECT AUDITOR"
echo "============================================================"

cat > code/scripts/learning/c15_final_audit_B.py <<'PY'
#!/usr/bin/env python3

from pathlib import Path
import runpy
import sys

import pandas as pd


ROOT = Path(
    __file__
).resolve().parents[3]

CLEAN = (
    ROOT
    / "assets/anchors/C15_clean"
)

AUDITOR = (
    ROOT
    / "code/scripts/learning"
    / "c15d_audit_B_fine_budget.py"
)

_original_read_csv = pd.read_csv


def redirected_read_csv(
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

        is_b_file = (
            name.startswith(
                "C12D_EVAL_B_N"
            )
            or
            name.startswith(
                "C12D_ANCHORS_B_N"
            )
        )

        if (
            is_b_file
            and name.endswith(".csv")
            and "C12d" in p.parts
        ):

            try:
                N = int(
                    name
                    .split("_N", 1)[1]
                    .split(".", 1)[0]
                )
            except Exception:
                N = None

            if (
                N is not None
                and 8 <= N <= 15
            ):

                target = (
                    CLEAN
                    / name
                )

                if not target.exists():
                    raise FileNotFoundError(
                        target
                    )

                print(
                    "[C15 FINAL REDIRECT]",
                    p,
                    "->",
                    target,
                    flush=True,
                )

                return _original_read_csv(
                    target,
                    *args,
                    **kwargs,
                )

    return _original_read_csv(
        path,
        *args,
        **kwargs,
    )


# pandas is a shared module object:
# when the original auditor imports pandas,
# it receives this patched read_csv.
pd.read_csv = redirected_read_csv

if not AUDITOR.exists():
    raise FileNotFoundError(
        AUDITOR
    )

sys.argv[0] = str(
    AUDITOR
)

runpy.run_path(
    str(AUDITOR),
    run_name="__main__",
)
PY


python -m py_compile \
    code/scripts/learning/c15_final_audit_B.py

RC=$?

if [ "$RC" -ne 0 ]; then
    echo
    echo "STOP: final auditor does not compile."
    echo "NO SLURM JOB SUBMITTED."
    exit 1
fi

echo "Python compile: PASS"


echo
echo "============================================================"
echo "3) VERIFY CLEAN SCHEMA AGAINST B16 BYTE-FOR-BYTE BY COLUMN"
echo "============================================================"

python - <<'PY'
from pathlib import Path
import pandas as pd

ref = Path(
    "assets/anchors/C12d"
)

clean = Path(
    "assets/anchors/C15_clean"
)

for kind in [
    "ANCHORS",
    "EVAL",
]:

    template = list(
        pd.read_csv(
            ref
            / f"C12D_{kind}_B_N016.csv",
            nrows=0,
        ).columns
    )

    for N in range(8, 16):

        p = (
            clean
            / f"C12D_{kind}_B_N{N:03d}.csv"
        )

        cols = list(
            pd.read_csv(
                p,
                nrows=0,
            ).columns
        )

        if cols != template:
            raise RuntimeError(
                f"Schema mismatch: {p}"
            )

print(
    "ALL B8-B15 SCHEMAS MATCH VALID B16: PASS"
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo
    echo "STOP: schema validation failed."
    echo "NO SLURM JOB SUBMITTED."
    exit 1
fi


echo
echo "============================================================"
echo "4) CREATE SINGLE GPU PREFLIGHT"
echo "============================================================"

cat > code/scripts/hpc/C15_FINAL_PREF.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C15_FINAL_PREF
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C15_FINAL_PREF_%j.out
#SBATCH --error=results/logs/C15_FINAL_PREF_%j.err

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

python \
    code/scripts/learning/c15_final_audit_B.py \
    --branch B \
    --budget 8 \
    --seed 12345 \
    --steps 10000
SLURM


echo
echo "============================================================"
echo "5) CREATE 24-AUDIT ARRAY"
echo "============================================================"

cat > code/scripts/hpc/C15_FINAL_B08_15.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C15_FINAL_B
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-23
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C15_FINAL_B_%A_%a.out
#SBATCH --error=results/logs/C15_FINAL_B_%A_%a.err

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

BUDGETS=(8 9 10 11 12 13 14 15)
SEEDS=(12345 23456 34567)

TASK_ID="$SLURM_ARRAY_TASK_ID"

BUDGET_INDEX=$(( TASK_ID / 3 ))
SEED_INDEX=$(( TASK_ID % 3 ))

BUDGET="${BUDGETS[$BUDGET_INDEX]}"
SEED="${SEEDS[$SEED_INDEX]}"

echo "============================================================"
echo "C15 FINAL B AUDIT"
echo "task   = $TASK_ID"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
    code/scripts/learning/c15_final_audit_B.py \
    --branch B \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000
SLURM


bash -n \
    code/scripts/hpc/C15_FINAL_PREF.slurm

PREF_SYNTAX=$?

bash -n \
    code/scripts/hpc/C15_FINAL_B08_15.slurm

ARRAY_SYNTAX=$?

if [ "$PREF_SYNTAX" -ne 0 ] || \
   [ "$ARRAY_SYNTAX" -ne 0 ]; then

    echo "STOP: Slurm syntax error."
    echo "NO JOB SUBMITTED."
    exit 1
fi


echo
echo "============================================================"
echo "6) SUBMIT PREFLIGHT"
echo "============================================================"

RAW_PREF=$(
    sbatch \
        --parsable \
        code/scripts/hpc/C15_FINAL_PREF.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: preflight sbatch failed."
    exit 1
fi

PREF_JOBID="${RAW_PREF%%;*}"

echo "PREFLIGHT=$PREF_JOBID"


echo
echo "============================================================"
echo "7) SUBMIT ARRAY WITH AFTEROK"
echo "============================================================"

RAW_ARRAY=$(
    sbatch \
        --parsable \
        --dependency="afterok:${PREF_JOBID}" \
        code/scripts/hpc/C15_FINAL_B08_15.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: array sbatch failed."
    exit 1
fi

ARRAY_JOBID="${RAW_ARRAY%%;*}"

echo "ARRAY=$ARRAY_JOBID"


cat > \
results/learning/global_pinn/C15_B08_15_campaign/C15_FINAL_job_ids.env <<EOF
export C15_FINAL_PREF_JOBID="$PREF_JOBID"
export C15_FINAL_JOBID="$ARRAY_JOBID"
EOF


echo
echo "============================================================"
echo "READY"
echo "============================================================"
echo "PREFLIGHT = $PREF_JOBID"
echo "ARRAY     = $ARRAY_JOBID"
echo
echo "The 24 audits cannot start unless the"
echo "single N8/seed12345 preflight COMPLETES."
echo

squeue \
    -j "$PREF_JOBID,$ARRAY_JOBID" \
    -o "%.18i %.18j %.2t %.10M %.6D %R"

exit 0
