#!/bin/bash

set -u
set -o pipefail

ROOT="$WORK/Part_III"

cd "$ROOT" || exit 1

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

META="$ROOT/results/learning/global_pinn/C18_strict_budget_sweep"
LOGS="$ROOT/results/logs"

mkdir -p "$META" "$LOGS"

# ============================================================
# 0) KILL THE BROKEN ARRAY
# ============================================================

scancel 734079 2>/dev/null || true

echo "============================================================"
echo "BROKEN ARRAY 734079 CANCELLED"
echo "============================================================"


# ============================================================
# 1) UNIVERSAL TRAINER WRAPPER
#
# - reads the ACTUAL trainer --help
# - supplies --branch iff supported
# - supplies --core-scale iff supported
# - removes ONLY argparse's obsolete budget choices
# ============================================================

cat > code/scripts/learning/c18_train_cli_v2.py <<'PY'
#!/usr/bin/env python3

import argparse
import runpy
import subprocess
import sys
from pathlib import Path


ROOT = Path(
    __file__
).resolve().parents[3]

SCRIPTS = (
    ROOT
    / "code/scripts/learning"
)


wrapper = argparse.ArgumentParser()

wrapper.add_argument(
    "--branch",
    required=True,
    choices=["A", "B"],
)

wrapper.add_argument(
    "--budget",
    required=True,
    type=int,
)

wrapper.add_argument(
    "--seed",
    required=True,
    type=int,
)

wrapper.add_argument(
    "--steps",
    required=True,
    type=int,
)

args = wrapper.parse_args()


target = (
    SCRIPTS
    / (
        "c18_train_A_strict.py"
        if args.branch == "A"
        else "c18_train_B_strict.py"
    )
)


if not target.exists():
    raise FileNotFoundError(
        target
    )


# ------------------------------------------------------------
# Read the REAL CLI of the copied trainer.
# ------------------------------------------------------------

help_result = subprocess.run(
    [
        sys.executable,
        str(target),
        "--help",
    ],
    cwd=ROOT,
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)

help_text = help_result.stdout

if help_result.returncode != 0:
    raise RuntimeError(
        f"Cannot inspect {target}\n"
        f"{help_text}"
    )


print(
    "============================================================"
)
print(
    "C18 TRAIN WRAPPER V2"
)
print(
    "============================================================"
)
print(
    "target =",
    target,
)
print(
    "branch =",
    args.branch,
)
print(
    "budget =",
    args.budget,
)
print(
    "seed   =",
    args.seed,
)
print(
    "steps  =",
    args.steps,
)


# ------------------------------------------------------------
# Build args from what the trainer ACTUALLY accepts.
# ------------------------------------------------------------

target_args = []


if "--branch" in help_text:

    target_args += [
        "--branch",
        args.branch,
    ]


if "--budget" not in help_text:
    raise RuntimeError(
        f"{target} has no --budget argument"
    )

target_args += [
    "--budget",
    str(args.budget),
]


if "--seed" in help_text:

    target_args += [
        "--seed",
        str(args.seed),
    ]


if "--steps" in help_text:

    target_args += [
        "--steps",
        str(args.steps),
    ]


if "--core-scale" in help_text:

    if args.branch != "A":
        raise RuntimeError(
            "B trainer unexpectedly exposes "
            "--core-scale; refusing to guess."
        )

    target_args += [
        "--core-scale",
        "1.0",
    ]


if "--device" in help_text:

    target_args += [
        "--device",
        "cuda",
    ]


print(
    "argv   =",
    [str(target), *target_args],
    flush=True,
)


# ------------------------------------------------------------
# Remove ONLY the obsolete choices constraint on --budget.
#
# This leaves every other argparse validation untouched.
# ------------------------------------------------------------

original_add_argument = (
    argparse.ArgumentParser.add_argument
)


def patched_add_argument(
    self,
    *name_or_flags,
    **kwargs,
):

    if "--budget" in name_or_flags:

        kwargs.pop(
            "choices",
            None,
        )

    return original_add_argument(
        self,
        *name_or_flags,
        **kwargs,
    )


argparse.ArgumentParser.add_argument = (
    patched_add_argument
)


sys.argv = [
    str(target),
    *target_args,
]


runpy.run_path(
    str(target),
    run_name="__main__",
)
PY


# ============================================================
# 2) UNIVERSAL AUDIT WRAPPER
#
# Same budget-choice protection for the inherited auditor.
# ============================================================

cat > code/scripts/learning/c18_audit_cli_v2.py <<'PY'
#!/usr/bin/env python3

import argparse
import runpy
import sys
from pathlib import Path


ROOT = Path(
    __file__
).resolve().parents[3]

TARGET = (
    ROOT
    / "code/scripts/learning"
    / "c18_strict_full_domain_audit.py"
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--branch",
    required=True,
    choices=["A", "B"],
)

parser.add_argument(
    "--budget",
    required=True,
    type=int,
)

parser.add_argument(
    "--seed",
    required=True,
    type=int,
)

parser.add_argument(
    "--steps",
    required=True,
    type=int,
)

args = parser.parse_args()


if not TARGET.exists():
    raise FileNotFoundError(
        TARGET
    )


original_add_argument = (
    argparse.ArgumentParser.add_argument
)


def patched_add_argument(
    self,
    *name_or_flags,
    **kwargs,
):

    if "--budget" in name_or_flags:
        kwargs.pop(
            "choices",
            None,
        )

    return original_add_argument(
        self,
        *name_or_flags,
        **kwargs,
    )


argparse.ArgumentParser.add_argument = (
    patched_add_argument
)


sys.argv = [
    str(TARGET),

    "--branch",
    args.branch,

    "--budget",
    str(args.budget),

    "--seed",
    str(args.seed),

    "--steps",
    str(args.steps),
]


runpy.run_path(
    str(TARGET),
    run_name="__main__",
)
PY


python -m py_compile \
    code/scripts/learning/c18_train_cli_v2.py \
    code/scripts/learning/c18_audit_cli_v2.py

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: wrapper compilation failed."
    exit 1
fi


echo
echo "============================================================"
echo "2) STATIC CHECK OF C18 DATASETS"
echo "============================================================"

python - <<'PY'
from pathlib import Path
import pandas as pd


ROOT = Path(".")

OUT = (
    ROOT
    / "assets/anchors/C18_strict"
)


checks = [
    ("A", 25),
    ("A", 35),
    ("B", 5),
    ("B", 20),
]


for branch, budget in checks:

    a = (
        OUT
        / (
            f"C12D_ANCHORS_{branch}_"
            f"N{budget:03d}.csv"
        )
    )

    e = (
        OUT
        / (
            f"C12D_EVAL_{branch}_"
            f"N{budget:03d}.csv"
        )
    )

    if not a.exists():
        raise FileNotFoundError(a)

    if not e.exists():
        raise FileNotFoundError(e)

    da = pd.read_csv(
        a,
        low_memory=False,
    )

    de = pd.read_csv(
        e,
        low_memory=False,
    )

    expected_full = (
        3809
        if branch == "A"
        else 5403
    )

    if len(da) != budget:
        raise RuntimeError(
            f"{a}: expected {budget} anchors, "
            f"got {len(da)}"
        )

    if (
        len(da)
        + len(de)
        != expected_full
    ):
        raise RuntimeError(
            f"{branch}{budget}: "
            "anchor + holdout != full support"
        )

    overlap = (
        set(
            da[
                "global_index"
            ].astype(int)
        )
        &
        set(
            de[
                "global_index"
            ].astype(int)
        )
    )

    if overlap:
        raise RuntimeError(
            f"{branch}{budget}: "
            "anchor/eval leakage"
        )

    print(
        f"{branch}{budget}: "
        f"anchors={len(da)} "
        f"holdout={len(de)} "
        "PASS"
    )


print()
print(
    "STATIC DATA CHECK: PASS"
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: dataset check failed."
    exit 1
fi


# ============================================================
# 3) GPU SMOKE TEST
#
# Highest requested budget for each branch.
# 1 training step + checkpoint + full-domain audit.
# ============================================================

cat > code/scripts/hpc/C18_SMOKE_V2.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C18_SMOKE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C18_SMOKE_V2_%A_%a.out
#SBATCH --error=results/logs/C18_SMOKE_V2_%A_%a.err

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
    BUDGET=35

else

    BRANCH=B
    BUDGET=20

fi


SEED=987654
STEPS=1

RUN="$(
    printf \
      "%s_N%03d_seed%d_steps%d" \
      "$BRANCH" \
      "$BUDGET" \
      "$SEED" \
      "$STEPS"
)"


echo "============================================================"
echo "C18 SMOKE V2"
echo "branch = $BRANCH"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "steps  = $STEPS"
echo "============================================================"


python \
    code/scripts/learning/c18_train_cli_v2.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


CKPT="results/learning/global_pinn/C18_strict_train/${RUN}/checkpoint.pt"


if [ ! -f "$CKPT" ]; then

    echo "ERROR: checkpoint not produced:"
    echo "$CKPT"

    exit 1
fi


echo
echo "CHECKPOINT PASS:"
echo "$CKPT"


python \
    code/scripts/learning/c18_audit_cli_v2.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


POINTWISE="results/learning/global_pinn/C18_strict_audit/${RUN}/pointwise.csv"


if [ ! -f "$POINTWISE" ]; then

    echo "ERROR: full-domain pointwise audit absent:"
    echo "$POINTWISE"

    exit 1
fi


python - \
    "$POINTWISE" \
    "$BRANCH" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
branch = sys.argv[2]

df = pd.read_csv(
    path,
    low_memory=False,
)

expected = (
    3809
    if branch == "A"
    else 5403
)

if len(df) != expected:
    raise RuntimeError(
        f"{branch}: expected full-domain "
        f"n={expected}, got {len(df)}"
    )

required = {
    "cr_ref",
    "ci_ref",
    "cr_pred",
    "ci_pred",
    "p_rel_l2",
    "overlap",
}

missing = (
    required
    - set(df.columns)
)

if missing:
    raise RuntimeError(
        f"missing pointwise columns: "
        f"{sorted(missing)}"
    )

print(
    f"SMOKE {branch}: "
    f"full-domain n={len(df)} PASS"
)
PY


echo
echo "============================================================"
echo "C18 SMOKE V2 PASS"
echo "============================================================"
SLURM


# ============================================================
# 4) REAL 81-RUN ARRAY
# ============================================================

cat > code/scripts/hpc/C18_STRICT_V2.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C18_STR_V2
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-80
#SBATCH --time=20:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C18_STRICT_V2_%A_%a.out
#SBATCH --error=results/logs/C18_STRICT_V2_%A_%a.err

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


# 0..32  = A25..A35, 3 seeds each
# 33..80 = B05..B20, 3 seeds each

if [ "$TASK" -lt 33 ]; then

    BRANCH=A

    LOCAL="$TASK"

    BUDGET=$(( 25 + LOCAL / 3 ))
    SEED_INDEX=$(( LOCAL % 3 ))

else

    BRANCH=B

    LOCAL=$(( TASK - 33 ))

    BUDGET=$(( 5 + LOCAL / 3 ))
    SEED_INDEX=$(( LOCAL % 3 ))

fi


SEED="${SEEDS[$SEED_INDEX]}"
STEPS=10000


RUN="$(
    printf \
      "%s_N%03d_seed%d_steps%d" \
      "$BRANCH" \
      "$BUDGET" \
      "$SEED" \
      "$STEPS"
)"


echo "============================================================"
echo "C18 STRICT V2"
echo "task   = $TASK"
echo "branch = $BRANCH"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "run    = $RUN"
echo "============================================================"


python \
    code/scripts/learning/c18_train_cli_v2.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


CKPT="results/learning/global_pinn/C18_strict_train/${RUN}/checkpoint.pt"


if [ ! -f "$CKPT" ]; then

    echo "ERROR: training finished but checkpoint absent:"
    echo "$CKPT"

    exit 1
fi


python \
    code/scripts/learning/c18_audit_cli_v2.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


POINTWISE="results/learning/global_pinn/C18_strict_audit/${RUN}/pointwise.csv"


if [ ! -f "$POINTWISE" ]; then

    echo "ERROR: audit did not create pointwise.csv:"
    echo "$POINTWISE"

    exit 1
fi


python - \
    "$POINTWISE" \
    "$BRANCH" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
branch = sys.argv[2]

df = pd.read_csv(
    path,
    low_memory=False,
)

expected = (
    3809
    if branch == "A"
    else 5403
)

if len(df) != expected:
    raise RuntimeError(
        f"{branch}: expected {expected}, "
        f"got {len(df)}"
    )

print(
    f"FULL DOMAIN AUDIT PASS: "
    f"{branch} n={len(df)}"
)
PY


echo
echo "============================================================"
echo "TASK COMPLETE"
echo "$RUN"
echo "============================================================"
SLURM


bash -n \
    code/scripts/hpc/C18_SMOKE_V2.slurm

RC1=$?

bash -n \
    code/scripts/hpc/C18_STRICT_V2.slurm

RC2=$?

if [ "$RC1" -ne 0 ] || \
   [ "$RC2" -ne 0 ]; then

    echo "STOP: Slurm syntax check failed."
    exit 1
fi


# ============================================================
# 5) SUBMIT SMOKE FIRST
# ============================================================

RAW_SMOKE="$(
    sbatch \
        --parsable \
        code/scripts/hpc/C18_SMOKE_V2.slurm
)"

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: smoke submission failed."
    exit 1
fi

SMOKE="${RAW_SMOKE%%;*}"


# ============================================================
# 6) MAIN ARRAY ONLY AFTER BOTH SMOKE TASKS PASS
# ============================================================

RAW_MAIN="$(
    sbatch \
        --parsable \
        --dependency="afterok:${SMOKE}" \
        code/scripts/hpc/C18_STRICT_V2.slurm
)"

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: main submission failed."
    exit 1
fi

MAIN="${RAW_MAIN%%;*}"


cat > \
"$META/C18_JOB_IDS_V2.env" <<EOF
export C18_SMOKE_JOBID="$SMOKE"
export C18_JOBID="$MAIN"
EOF


echo
echo "============================================================"
echo "C18 V2 SUBMITTED"
echo "============================================================"

echo "SMOKE = $SMOKE"
echo "MAIN  = $MAIN"

echo

squeue \
    -j "$SMOKE,$MAIN" \
    -o "%.22i %.24j %.2t %.10M %.12l %.45R"

exit 0
