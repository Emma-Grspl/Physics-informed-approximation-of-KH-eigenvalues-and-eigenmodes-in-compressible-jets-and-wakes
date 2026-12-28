#!/bin/bash

set -u
set -o pipefail

ROOT="$WORK/Part_III"
GLOBAL="$ROOT/results/learning/global_pinn"
STAGE="$GLOBAL/C16_checkpoints"
OUT="$GLOBAL/C16_full_domain_results"

cd "$ROOT" || {
    echo "ERROR: cannot enter $ROOT"
    exit 1
}

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

mkdir -p \
    "$STAGE" \
    "$OUT" \
    "$ROOT/results/logs"


echo "================================================================"
echo "1) DISCOVER + STAGE FINAL A30 / B09 CHECKPOINTS"
echo "================================================================"

python - <<'PY'
from pathlib import Path
import hashlib
import json
import re
import shutil

ROOT = Path(".")
GLOBAL = ROOT / "results/learning/global_pinn"
STAGE = GLOBAL / "C16_checkpoints"

STAGE.mkdir(
    parents=True,
    exist_ok=True,
)

SEEDS = [
    12345,
    23456,
    34567,
]


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            x = f.read(1024 * 1024)
            if not x:
                break
            h.update(x)

    return h.hexdigest()


def status_text(checkpoint):
    texts = []

    for p in [
        checkpoint.parent / "status.json",
        checkpoint.parent / "config.json",
        checkpoint.parent / "metadata.json",
    ]:
        if p.exists():
            try:
                texts.append(
                    p.read_text(
                        errors="replace"
                    )
                )
            except Exception:
                pass

    return "\n".join(texts).lower()


def discover_A30(seed):

    candidates = []

    seed_token = f"seed{seed}"

    for name in [
        "checkpoint.pt",
        "final_checkpoint.pt",
    ]:

        for p in GLOBAL.rglob(name):

            sp = str(p)

            if any(
                x in sp
                for x in [
                    "C16_checkpoints",
                    "C16_full_domain_results",
                ]
            ):
                continue

            low = sp.lower()

            if seed_token.lower() not in low:
                continue

            # Accept N30 / N030 naming,
            # regardless of suffix after seed/steps.
            if not re.search(
                r"a[_-]?n0*30(?:[_/.-]|$)",
                low,
            ):
                continue

            candidates.append(
                p
            )

    if not candidates:
        raise FileNotFoundError(
            f"No A30 checkpoint candidate "
            f"found for seed {seed}"
        )

    # --------------------------------------------------------
    # We know the final A model is the corefactor architecture.
    # Prefer candidates with explicit evidence of that fact.
    # --------------------------------------------------------

    scored = []

    for p in candidates:

        low = str(p).lower()
        meta = status_text(p)

        score = 0

        if "c14" in low:
            score += 10

        if "corefactor" in low:
            score += 100

        if "core_factor" in low:
            score += 100

        if "core1" in low:
            score += 100

        if "corefactor" in meta:
            score += 100

        if "core_factor" in meta:
            score += 100

        if '"core_scale": 1' in meta:
            score += 100

        if '"core_scale": 1.0' in meta:
            score += 100

        if p.name == "checkpoint.pt":
            score += 2

        scored.append(
            (
                score,
                p,
                sha256(p),
            )
        )

    print()
    print(
        f"A30 seed {seed} candidates:"
    )

    for score, p, digest in sorted(
        scored,
        key=lambda x: (
            -x[0],
            str(x[1]),
        ),
    ):
        print(
            f"  score={score:3d} "
            f"sha={digest[:12]} "
            f"{p}"
        )

    max_score = max(
        x[0]
        for x in scored
    )

    best = [
        x
        for x in scored
        if x[0] == max_score
    ]

    hashes = {
        x[2]
        for x in best
    }

    if len(hashes) != 1:
        raise RuntimeError(
            f"A30 seed {seed}: several distinct "
            "best checkpoint candidates remain. "
            "Refusing to guess."
        )

    # Same hash duplicated in several locations is harmless.
    chosen = sorted(
        [
            x[1]
            for x in best
        ],
        key=str,
    )[0]

    return chosen


def discover_B09(seed):

    expected = (
        GLOBAL
        / "C15a"
        / (
            f"B_N009_seed{seed}_"
            "steps10000"
        )
        / "checkpoint.pt"
    )

    if not expected.exists():
        raise FileNotFoundError(
            expected
        )

    return expected


manifest = []

for branch, budget in [
    ("A", 30),
    ("B", 9),
]:

    for seed in SEEDS:

        if branch == "A":
            ckpt = discover_A30(
                seed
            )
        else:
            ckpt = discover_B09(
                seed
            )

        run = (
            f"{branch}_N{budget:03d}_"
            f"seed{seed}_steps10000"
        )

        src_dir = (
            ckpt.parent.resolve()
        )

        dst = STAGE / run

        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            shutil.rmtree(dst)

        dst.symlink_to(
            src_dir,
            target_is_directory=True,
        )

        staged = (
            dst
            / ckpt.name
        )

        # Auditor expects checkpoint.pt.
        # If source is final_checkpoint.pt,
        # create an isolated C16 directory instead.
        if ckpt.name != "checkpoint.pt":

            dst.unlink()

            dst.mkdir(
                parents=True,
            )

            (
                dst
                / "checkpoint.pt"
            ).symlink_to(
                ckpt.resolve()
            )

            for extra in [
                "status.json",
                "config.json",
                "metadata.json",
            ]:
                q = src_dir / extra

                if q.exists():
                    (
                        dst
                        / extra
                    ).symlink_to(
                        q.resolve()
                    )

        final_ckpt = (
            dst
            / "checkpoint.pt"
        )

        if not final_ckpt.exists():
            raise RuntimeError(
                f"Broken C16 staging: "
                f"{final_ckpt}"
            )

        digest = sha256(
            final_ckpt
        )

        print()
        print(
            f"STAGED {run}"
        )
        print(
            f"  source = {ckpt}"
        )
        print(
            f"  C16    = {final_ckpt}"
        )
        print(
            f"  sha256 = {digest}"
        )

        manifest.append(
            {
                "branch": branch,
                "budget": budget,
                "seed": seed,
                "source_checkpoint":
                    str(ckpt),
                "staged_checkpoint":
                    str(final_ckpt),
                "sha256": digest,
            }
        )


manifest_path = (
    STAGE
    / "C16_FINAL_CHECKPOINTS.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2,
    )
    + "\n"
)

print()
print(
    "========================================"
)
print(
    "CHECKPOINT DISCOVERY/STAGING: PASS"
)
print(
    "========================================"
)
print(
    manifest_path
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo
    echo "STOP: checkpoint discovery failed."
    echo "NO JOB SUBMITTED."
    exit 1
fi


echo
echo "================================================================"
echo "2) CHECK THE 6 STAGED CHECKPOINTS"
echo "================================================================"

for branch_budget in \
    A_N030 \
    B_N009
do
    for seed in \
        12345 \
        23456 \
        34567
    do
        p="$STAGE/${branch_budget}_seed${seed}_steps10000/checkpoint.pt"

        if [ ! -e "$p" ]; then
            echo "MISSING: $p"
            exit 1
        fi

        echo "PASS: $p"
    done
done


echo
echo "================================================================"
echo "3) BUILD C16 AUDITOR FROM VALIDATED C15 AUDITOR"
echo "================================================================"

python - <<'PY'
from pathlib import Path

src = Path(
    "code/scripts/learning/"
    "c15d_audit_B_fine_budget.py"
)

dst = Path(
    "code/scripts/learning/"
    "c16_full_domain_audit_impl.py"
)

if not src.exists():
    raise FileNotFoundError(src)

s = src.read_text()

# Work only on the new C16 copy.
s = s.replace(
    "C15a",
    "C16_checkpoints",
)

s = s.replace(
    "C12d",
    "C16_full_domain",
)

s = s.replace(
    "C15b",
    "C16_full_domain_results",
)

dst.write_text(s)

if "C15a" in s:
    raise RuntimeError(
        "C15a remains in C16 implementation"
    )

if "C12d" in s:
    raise RuntimeError(
        "C12d remains in C16 implementation"
    )

print(
    "created:",
    dst,
)
print(
    "C16 path isolation: PASS"
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: C16 auditor copy failed."
    exit 1
fi


echo
echo "================================================================"
echo "4) CREATE ARCHITECTURE-SAFE C16 WRAPPER"
echo "================================================================"

cat > code/scripts/learning/c16_full_domain_audit.py <<'PY'
#!/usr/bin/env python3

from pathlib import Path
import runpy
import sys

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

        return GlobalKHPINNACoreFactor(
            *args,
            **kwargs,
        )

    return OriginalGlobalKHPINN(
        *args,
        **kwargs,
    )


# The copied auditor imports:
#
# from code.models.global_kh_pinn import GlobalKHPINN
#
# therefore patch the module BEFORE executing it.
base_model.GlobalKHPINN = (
    C16GlobalKHPINN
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
    code/scripts/learning/c16_full_domain_audit_impl.py \
    code/scripts/learning/c16_full_domain_audit.py

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: C16 compile failed."
    exit 1
fi

echo "C16 compile: PASS"


echo
echo "================================================================"
echo "5) CREATE A+B PREFLIGHT"
echo "================================================================"

cat > code/scripts/hpc/C16_PREFLIGHT_V2.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C16_PREF_V2
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C16_PREF_V2_%A_%a.out
#SBATCH --error=results/logs/C16_PREF_V2_%A_%a.err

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
else
    BRANCH=B
    BUDGET=9
fi

SEED=12345

echo "========================================"
echo "C16 PREFLIGHT V2"
echo "branch = $BRANCH"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "========================================"

python \
    code/scripts/learning/c16_full_domain_audit.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000
SLURM


echo
echo "================================================================"
echo "6) CREATE FINAL FULL-DOMAIN ×3 ARRAY"
echo "================================================================"

cat > code/scripts/hpc/C16_FULL_DOMAIN_X3_V2.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C16_FULL_V2
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-5
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C16_FULL_V2_%A_%a.out
#SBATCH --error=results/logs/C16_FULL_V2_%A_%a.err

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

echo "========================================"
echo "C16 FINAL FULL DOMAIN ×3"
echo "task   = $TASK"
echo "branch = $BRANCH"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "========================================"

python \
    code/scripts/learning/c16_full_domain_audit.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000
SLURM


bash -n \
    code/scripts/hpc/C16_PREFLIGHT_V2.slurm

RC1=$?

bash -n \
    code/scripts/hpc/C16_FULL_DOMAIN_X3_V2.slurm

RC2=$?

if [ "$RC1" -ne 0 ] || [ "$RC2" -ne 0 ]; then
    echo "STOP: Slurm syntax error."
    exit 1
fi


echo
echo "================================================================"
echo "7) SUBMIT PREFLIGHT"
echo "================================================================"

RAW_PREF=$(
    sbatch \
        --parsable \
        code/scripts/hpc/C16_PREFLIGHT_V2.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: sbatch preflight failed."
    exit 1
fi

PREF="${RAW_PREF%%;*}"

echo "PREFLIGHT=$PREF"


echo
echo "================================================================"
echo "8) SUBMIT FINAL ARRAY — AFTEROK PREFLIGHT"
echo "================================================================"

RAW_FULL=$(
    sbatch \
        --parsable \
        --dependency="afterok:${PREF}" \
        code/scripts/hpc/C16_FULL_DOMAIN_X3_V2.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: sbatch final array failed."
    exit 1
fi

FULL="${RAW_FULL%%;*}"

echo "FULL=$FULL"

cat > \
results/learning/global_pinn/C16_full_domain_results/C16_JOB_IDS_V2.env <<EOF
export C16_PREF_JOBID="$PREF"
export C16_FULL_JOBID="$FULL"
EOF


echo
echo "================================================================"
echo "C16 RUNNING"
echo "================================================================"

squeue \
    -j "$PREF,$FULL" \
    -o "%.18i %.18j %.2t %.10M %.6D %R"

exit 0
