#!/bin/bash

set -u
set -o pipefail

ROOT="$WORK/Part_III"
cd "$ROOT" || exit 1

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

META="$ROOT/results/learning/global_pinn/C18_strict_budget_sweep"

mkdir -p \
    "$META" \
    "$ROOT/results/logs" \
    "$ROOT/results/learning/global_pinn/C18_checkpoint_stage" \
    "$ROOT/results/learning/global_pinn/C18_strict_audit_v3"

# Broken dependency can never be satisfied.
scancel 734265 2>/dev/null || true


echo "============================================================"
echo "1) CREATE TRAIN WRAPPER V3"
echo "============================================================"

cat > code/scripts/learning/c18_train_cli_v3.py <<'PY'
#!/usr/bin/env python3

import argparse
import json
import runpy
import subprocess
import sys
from pathlib import Path

import torch


ROOT = Path(
    __file__
).resolve().parents[3]

SCRIPT_DIR = (
    ROOT
    / "code/scripts/learning"
)

STAGE_ROOT = (
    ROOT
    / "results/learning/global_pinn"
    / "C18_checkpoint_stage"
)


# ============================================================
# Wrapper CLI
# ============================================================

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


if args.branch == "A":
    target = (
        SCRIPT_DIR
        / "c18_train_A_strict.py"
    )
else:
    target = (
        SCRIPT_DIR
        / "c18_train_B_strict.py"
    )


if not target.exists():
    raise FileNotFoundError(
        target
    )


# ============================================================
# Read actual trainer CLI
# ============================================================

probe = subprocess.run(
    [
        sys.executable,
        str(target),
        "--help",
    ],
    cwd=ROOT,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

if probe.returncode != 0:
    raise RuntimeError(
        probe.stdout
    )

help_text = probe.stdout


argv = []


if "--branch" in help_text:

    argv += [
        "--branch",
        args.branch,
    ]


if "--budget" not in help_text:
    raise RuntimeError(
        f"{target} has no --budget"
    )

argv += [
    "--budget",
    str(args.budget),
]


if "--seed" in help_text:

    argv += [
        "--seed",
        str(args.seed),
    ]


if "--steps" in help_text:

    argv += [
        "--steps",
        str(args.steps),
    ]


if "--core-scale" in help_text:

    if args.branch != "A":
        raise RuntimeError(
            "Unexpected --core-scale on B trainer"
        )

    argv += [
        "--core-scale",
        "1.0",
    ]


if "--device" in help_text:

    argv += [
        "--device",
        "cuda",
    ]


# ============================================================
# Canonical C18 run name
# ============================================================

run = (
    f"{args.branch}_"
    f"N{args.budget:03d}_"
    f"seed{args.seed}_"
    f"steps{args.steps}"
)

stage_dir = (
    STAGE_ROOT
    / run
)

stage_dir.mkdir(
    parents=True,
    exist_ok=True,
)

staged_ckpt = (
    stage_dir
    / "checkpoint.pt"
)


if staged_ckpt.is_symlink():
    staged_ckpt.unlink()
elif staged_ckpt.exists():
    raise RuntimeError(
        f"Refusing to overwrite "
        f"{staged_ckpt}"
    )


# ============================================================
# Remove ONLY old argparse budget choices.
# ============================================================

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


# ============================================================
# Intercept actual checkpoint save.
#
# No guessing of output directory.
# ============================================================

original_torch_save = (
    torch.save
)

captured = []


def captured_save(
    obj,
    f,
    *save_args,
    **save_kwargs,
):

    result = original_torch_save(
        obj,
        f,
        *save_args,
        **save_kwargs,
    )

    try:
        p = Path(f)
    except TypeError:
        return result

    if p.name != "checkpoint.pt":
        return result

    if not p.is_absolute():
        p = (
            Path.cwd()
            / p
        )

    p = p.resolve()

    if not p.exists():
        raise RuntimeError(
            f"torch.save returned but "
            f"{p} does not exist"
        )

    if staged_ckpt.is_symlink():
        staged_ckpt.unlink()

    staged_ckpt.symlink_to(
        p
    )

    captured.append(
        str(p)
    )

    print(
        "[C18 CHECKPOINT CAPTURE]",
        p,
        "->",
        staged_ckpt,
        flush=True,
    )

    return result


torch.save = captured_save


print(
    "============================================================"
)
print(
    "C18 TRAIN V3"
)
print(
    "============================================================"
)
print(
    "trainer =",
    target,
)
print(
    "branch  =",
    args.branch,
)
print(
    "budget  =",
    args.budget,
)
print(
    "seed    =",
    args.seed,
)
print(
    "steps   =",
    args.steps,
)
print(
    "argv    =",
    argv,
)
print(
    "stage   =",
    staged_ckpt,
)
print(
    "============================================================",
    flush=True,
)


sys.argv = [
    str(target),
    *argv,
]


runpy.run_path(
    str(target),
    run_name="__main__",
)


# ============================================================
# Hard post-condition
# ============================================================

if not captured:
    raise RuntimeError(
        "Trainer completed but no "
        "torch.save(...checkpoint.pt) "
        "was observed."
    )


if not staged_ckpt.exists():
    raise RuntimeError(
        f"Staged checkpoint missing: "
        f"{staged_ckpt}"
    )


manifest = {
    "branch":
        args.branch,

    "budget":
        args.budget,

    "seed":
        args.seed,

    "steps":
        args.steps,

    "source_checkpoint":
        captured[-1],

    "staged_checkpoint":
        str(staged_ckpt),
}


(
    stage_dir
    / "checkpoint_source.json"
).write_text(
    json.dumps(
        manifest,
        indent=2,
    )
    + "\n"
)


print()
print(
    "C18 CHECKPOINT STAGING: PASS"
)
print(
    "source =",
    captured[-1],
)
print(
    "stage  =",
    staged_ckpt,
)
PY


echo
echo "============================================================"
echo "2) CREATE AUDITOR V3 FROM WORKING C18 AUDITOR"
echo "============================================================"

python - <<'PY'
from pathlib import Path


src = Path(
    "code/scripts/learning/"
    "c18_strict_audit_impl.py"
)

dst = Path(
    "code/scripts/learning/"
    "c18_v3_audit_impl.py"
)


if not src.exists():
    raise FileNotFoundError(
        src
    )


s = src.read_text()


s = s.replace(
    "C18_strict_train",
    "C18_checkpoint_stage",
)

s = s.replace(
    "C18_strict_audit",
    "C18_strict_audit_v3",
)


dst.write_text(
    s
)


wrapper_src = Path(
    "code/scripts/learning/"
    "c18_strict_full_domain_audit.py"
)

wrapper_dst = Path(
    "code/scripts/learning/"
    "c18_full_domain_audit_v3.py"
)


if not wrapper_src.exists():
    raise FileNotFoundError(
        wrapper_src
    )


w = wrapper_src.read_text()

w = w.replace(
    "c18_strict_audit_impl.py",
    "c18_v3_audit_impl.py",
)

wrapper_dst.write_text(
    w
)


print(
    "created:",
    dst,
)

print(
    "created:",
    wrapper_dst,
)
PY


python -m py_compile \
    code/scripts/learning/c18_train_cli_v3.py \
    code/scripts/learning/c18_v3_audit_impl.py \
    code/scripts/learning/c18_full_domain_audit_v3.py

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: Python compile failed."
    exit 1
fi


echo
echo "============================================================"
echo "3) CREATE V3 SMOKE"
echo "============================================================"

cat > code/scripts/hpc/C18_SMOKE_V3.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C18_SMK_V3
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C18_SMOKE_V3_%A_%a.out
#SBATCH --error=results/logs/C18_SMOKE_V3_%A_%a.err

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
    EXPECTED=3809
else
    BRANCH=B
    BUDGET=20
    EXPECTED=5403
fi


SEED=987655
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
echo "C18 SMOKE V3"
echo "branch=$BRANCH"
echo "budget=$BUDGET"
echo "seed=$SEED"
echo "============================================================"


python \
    code/scripts/learning/c18_train_cli_v3.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


CKPT="results/learning/global_pinn/C18_checkpoint_stage/${RUN}/checkpoint.pt"

test -f "$CKPT"


echo
echo "STAGED CHECKPOINT:"
readlink -f "$CKPT"


python \
    code/scripts/learning/c18_full_domain_audit_v3.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


POINTWISE="results/learning/global_pinn/C18_strict_audit_v3/${RUN}/pointwise.csv"

test -f "$POINTWISE"


python - \
    "$POINTWISE" \
    "$EXPECTED" <<'PY'
import sys
import pandas as pd

p = sys.argv[1]
expected = int(
    sys.argv[2]
)

df = pd.read_csv(
    p,
    low_memory=False,
)

if len(df) != expected:
    raise RuntimeError(
        f"expected {expected}, "
        f"got {len(df)}"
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
        f"missing columns: "
        f"{sorted(missing)}"
    )

print(
    "FULL-DOMAIN AUDIT:",
    len(df),
    "PASS",
)
PY


echo
echo "============================================================"
echo "C18 SMOKE V3 PASS"
echo "============================================================"
SLURM


echo
echo "============================================================"
echo "4) CREATE V3 MAIN ARRAY"
echo "============================================================"

cat > code/scripts/hpc/C18_STRICT_V3.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C18_STR_V3
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-80
#SBATCH --time=20:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C18_STRICT_V3_%A_%a.out
#SBATCH --error=results/logs/C18_STRICT_V3_%A_%a.err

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
echo "C18 STRICT V3"
echo "task=$TASK"
echo "branch=$BRANCH"
echo "budget=$BUDGET"
echo "seed=$SEED"
echo "============================================================"


python \
    code/scripts/learning/c18_train_cli_v3.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


CKPT="results/learning/global_pinn/C18_checkpoint_stage/${RUN}/checkpoint.pt"

test -f "$CKPT"


python \
    code/scripts/learning/c18_full_domain_audit_v3.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps "$STEPS"


POINTWISE="results/learning/global_pinn/C18_strict_audit_v3/${RUN}/pointwise.csv"

test -f "$POINTWISE"


echo
echo "============================================================"
echo "C18 TASK PASS"
echo "$RUN"
echo "============================================================"
SLURM


bash -n \
    code/scripts/hpc/C18_SMOKE_V3.slurm

RC1=$?

bash -n \
    code/scripts/hpc/C18_STRICT_V3.slurm

RC2=$?

if [ "$RC1" -ne 0 ] || [ "$RC2" -ne 0 ]; then
    echo "STOP: Slurm syntax failure."
    exit 1
fi


echo
echo "============================================================"
echo "5) SUBMIT SMOKE"
echo "============================================================"

RAW_SMOKE="$(
    sbatch \
        --parsable \
        code/scripts/hpc/C18_SMOKE_V3.slurm
)"

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: smoke sbatch failed."
    exit 1
fi

SMOKE="${RAW_SMOKE%%;*}"


echo
echo "============================================================"
echo "6) SUBMIT MAIN WITH AFTEROK"
echo "============================================================"

RAW_MAIN="$(
    sbatch \
        --parsable \
        --dependency="afterok:${SMOKE}" \
        code/scripts/hpc/C18_STRICT_V3.slurm
)"

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: main sbatch failed."
    exit 1
fi

MAIN="${RAW_MAIN%%;*}"


cat > \
"$META/C18_JOB_IDS_V3.env" <<EOF
export C18_SMOKE_JOBID="$SMOKE"
export C18_JOBID="$MAIN"
EOF


echo
echo "SMOKE=$SMOKE"
echo "MAIN=$MAIN"
echo

squeue \
    -j "$SMOKE,$MAIN" \
    -o "%.22i %.24j %.2t %.10M %.12l %.45R"

exit 0
