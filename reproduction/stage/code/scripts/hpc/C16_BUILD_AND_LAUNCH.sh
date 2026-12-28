#!/bin/bash

set -u
set -o pipefail

ROOT="$WORK/Part_III"

if ! cd "$ROOT"; then
    echo "ERROR: cannot enter $ROOT"
    exit 1
fi

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

ASSET_OUT="$ROOT/assets/anchors/C16_full_domain"
CKPT_STAGE="$ROOT/results/learning/global_pinn/C16_checkpoints"
RESULT_OUT="$ROOT/results/learning/global_pinn/C16_full_domain_results"
LOGDIR="$ROOT/results/logs"

mkdir -p \
    "$ASSET_OUT" \
    "$CKPT_STAGE" \
    "$RESULT_OUT" \
    "$LOGDIR"

echo "============================================================"
echo "C16.1 — BUILD FULL-DOMAIN DATASETS"
echo "============================================================"

python - <<'PY'
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(".")

OUT = (
    ROOT
    / "assets/anchors/C16_full_domain"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

specs = {
    "A": {
        "budget": 30,
        "expected": 3809,
        "anchor": (
            ROOT
            / "assets/anchors/C12d"
            / "C12D_ANCHORS_A_N030.csv"
        ),
        "eval": (
            ROOT
            / "assets/anchors/C12d"
            / "C12D_EVAL_A_N030.csv"
        ),
        "reference": (
            ROOT
            / "classical_ref/spectral/C11"
            / "reference_jet_branchA_full.csv"
        ),
    },

    "B": {
        "budget": 9,
        "expected": 5403,
        "anchor": (
            ROOT
            / "assets/anchors/C15_clean"
            / "C12D_ANCHORS_B_N009.csv"
        ),
        "eval": (
            ROOT
            / "assets/anchors/C15_clean"
            / "C12D_EVAL_B_N009.csv"
        ),
        "reference": (
            ROOT
            / "classical_ref/spectral/C11"
            / "reference_jet_branchB_full.csv"
        ),
    },
}


for branch, cfg in specs.items():

    print()
    print(
        "=" * 100
    )
    print(
        f"BRANCH {branch}"
    )
    print(
        "=" * 100
    )

    for key in [
        "anchor",
        "eval",
        "reference",
    ]:
        if not cfg[key].exists():
            raise FileNotFoundError(
                cfg[key]
            )

    anchors = pd.read_csv(
        cfg["anchor"],
        low_memory=False,
    )

    holdout = pd.read_csv(
        cfg["eval"],
        low_memory=False,
    )

    ref = pd.read_csv(
        cfg["reference"],
        low_memory=False,
    )

    for name, df in [
        ("anchors", anchors),
        ("holdout", holdout),
        ("reference", ref),
    ]:
        if "global_index" not in df.columns:
            raise RuntimeError(
                f"{branch} {name}: "
                "global_index missing"
            )

    # Union = anchors + former holdout.
    # Keep all useful columns but DO NOT keep
    # diagnostic_complexity_score because the modal auditor
    # joins the frozen C12a diagnostic itself.
    full = pd.concat(
        [
            anchors,
            holdout,
        ],
        ignore_index=True,
        sort=False,
    )

    for unwanted in [
        "diagnostic_complexity_score",
    ]:
        if unwanted in full.columns:
            full = full.drop(
                columns=[unwanted]
            )

    full["global_index"] = (
        full["global_index"]
        .astype(int)
    )

    if full["global_index"].duplicated().any():

        dup = (
            full.loc[
                full["global_index"].duplicated(
                    keep=False
                ),
                "global_index",
            ]
            .tolist()[:20]
        )

        raise RuntimeError(
            f"{branch}: duplicate global_index "
            f"in full domain: {dup}"
        )

    full = (
        full
        .sort_values("global_index")
        .reset_index(drop=True)
    )

    expected = cfg["expected"]

    if len(full) != expected:
        raise RuntimeError(
            f"{branch}: expected {expected} "
            f"full-domain rows, got {len(full)}"
        )

    ref_ids = set(
        ref["global_index"]
        .astype(int)
    )

    full_ids = set(
        full["global_index"]
        .astype(int)
    )

    if full_ids != ref_ids:

        missing = sorted(
            ref_ids - full_ids
        )[:20]

        extra = sorted(
            full_ids - ref_ids
        )[:20]

        raise RuntimeError(
            f"{branch}: C16 support != C11 support\n"
            f"missing={missing}\n"
            f"extra={extra}"
        )

    # Strong spectral-reference consistency check.
    if (
        "cr" in full.columns
        and "cr" in ref.columns
        and "ci" in full.columns
        and "ci" in ref.columns
    ):

        chk = (
            full[
                [
                    "global_index",
                    "cr",
                    "ci",
                ]
            ]
            .merge(
                ref[
                    [
                        "global_index",
                        "cr",
                        "ci",
                    ]
                ],
                on="global_index",
                suffixes=("_c16", "_c11"),
                validate="one_to_one",
            )
        )

        cr_diff = np.max(
            np.abs(
                chk["cr_c16"]
                - chk["cr_c11"]
            )
        )

        ci_diff = np.max(
            np.abs(
                chk["ci_c16"]
                - chk["ci_c11"]
            )
        )

        if (
            cr_diff > 1e-12
            or ci_diff > 1e-12
        ):
            raise RuntimeError(
                f"{branch}: C16/C11 spectral "
                "reference mismatch: "
                f"cr={cr_diff:.3e}, "
                f"ci={ci_diff:.3e}"
            )

        print(
            f"C11 spectral identity: "
            f"max Δcr={cr_diff:.3e}, "
            f"max Δci={ci_diff:.3e}"
        )

    budget = cfg["budget"]

    target = (
        OUT
        / (
            f"C12D_EVAL_{branch}_"
            f"N{budget:03d}.csv"
        )
    )

    full.to_csv(
        target,
        index=False,
    )

    print(
        f"anchors  = {len(anchors)}"
    )
    print(
        f"holdout  = {len(holdout)}"
    )
    print(
        f"FULL     = {len(full)}"
    )
    print(
        f"target   = {target}"
    )
    print(
        "support  = EXACT C11 MATCH"
    )


print()
print(
    "=" * 100
)
print(
    "C16 FULL-DOMAIN DATASETS: PASS"
)
print(
    "=" * 100
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: C16 dataset construction failed."
    exit 1
fi


echo
echo "============================================================"
echo "C16.2 — DISCOVER + STAGE FINAL CHECKPOINTS"
echo "============================================================"

python - <<'PY'
from pathlib import Path
import hashlib
import os
import shutil

ROOT = Path(".")
GLOBAL = (
    ROOT
    / "results/learning/global_pinn"
)

STAGE = (
    GLOBAL
    / "C16_checkpoints"
)

STAGE.mkdir(
    parents=True,
    exist_ok=True,
)

seeds = [
    12345,
    23456,
    34567,
]

specs = {
    "A": 30,
    "B": 9,
}


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:
            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


manifest = []


for branch, budget in specs.items():

    for seed in seeds:

        run = (
            f"{branch}_N{budget:03d}_"
            f"seed{seed}_steps10000"
        )

        if branch == "B":

            expected = (
                GLOBAL
                / "C15a"
                / run
                / "checkpoint.pt"
            )

            if not expected.exists():
                raise FileNotFoundError(
                    f"Expected final B checkpoint "
                    f"missing: {expected}"
                )

            candidates = [
                expected
            ]

        else:

            candidates = [
                p
                for p in GLOBAL.rglob(
                    f"{run}/checkpoint.pt"
                )
                if (
                    "C16_checkpoints"
                    not in p.parts
                    and
                    "C16_full_domain_results"
                    not in p.parts
                )
            ]

            # Prefer final C14-family A-corefactor runs.
            c14 = [
                p
                for p in candidates
                if any(
                    part.startswith("C14")
                    for part in p.parts
                )
            ]

            if c14:
                candidates = c14

        if not candidates:
            raise FileNotFoundError(
                f"No checkpoint found for {run}"
            )

        # If multiple paths contain the SAME checkpoint,
        # this is harmless. Different checkpoints are not.
        by_hash = {}

        for p in candidates:

            digest = sha256(p)

            by_hash.setdefault(
                digest,
                [],
            ).append(p)

        if len(by_hash) != 1:

            print()
            print(
                f"AMBIGUOUS CHECKPOINTS FOR {run}"
            )

            for digest, paths in by_hash.items():

                print(
                    digest
                )

                for p in paths:
                    print(
                        "   ",
                        p,
                    )

            raise RuntimeError(
                f"Several distinct checkpoints "
                f"found for {run}"
            )

        digest = next(
            iter(by_hash)
        )

        paths = sorted(
            by_hash[digest]
        )

        src_ckpt = paths[0]
        src_dir = (
            src_ckpt
            .parent
            .resolve()
        )

        dst = (
            STAGE
            / run
        )

        if (
            dst.exists()
            or dst.is_symlink()
        ):
            if dst.is_symlink():
                dst.unlink()
            else:
                shutil.rmtree(dst)

        dst.symlink_to(
            src_dir,
            target_is_directory=True,
        )

        check = (
            dst
            / "checkpoint.pt"
        )

        if not check.exists():
            raise RuntimeError(
                f"Broken staged checkpoint: {check}"
            )

        print(
            f"{run}"
        )
        print(
            f"  source = {src_dir}"
        )
        print(
            f"  sha256 = {digest}"
        )

        manifest.append(
            (
                branch,
                budget,
                seed,
                str(src_ckpt),
                digest,
            )
        )


manifest_path = (
    STAGE
    / "C16_FINAL_CHECKPOINTS.tsv"
)

with manifest_path.open("w") as f:

    f.write(
        "branch\tbudget\tseed\t"
        "checkpoint\tsha256\n"
    )

    for row in manifest:
        f.write(
            "\t".join(
                map(
                    str,
                    row,
                )
            )
            + "\n"
        )


print()
print(
    "CHECKPOINT STAGING: PASS"
)
print(
    manifest_path
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: checkpoint staging failed."
    exit 1
fi


echo
echo "============================================================"
echo "C16.3 — BUILD ISOLATED FULL-DOMAIN AUDITOR"
echo "============================================================"

python - <<'PY'
from pathlib import Path
import re

src = Path(
    "code/scripts/learning/"
    "c15d_audit_B_fine_budget.py"
)

dst = Path(
    "code/scripts/learning/"
    "c16_full_domain_audit.py"
)

if not src.exists():
    raise FileNotFoundError(src)

s = src.read_text()

# ------------------------------------------------------------
# 1. Never touch the frozen/validated C15 source.
#    Work only on the C16 copy.
# ------------------------------------------------------------

# Training checkpoints:
s = s.replace(
    "C15a",
    "C16_checkpoints",
)

# Full-domain evaluation CSVs:
s = s.replace(
    "C12d",
    "C16_full_domain",
)

# Isolated C16 result directory:
s = s.replace(
    "C15b",
    "C16_full_domain_results",
)

# ------------------------------------------------------------
# 2. A uses the frozen corefactor architecture.
#    B keeps the ordinary GlobalKHPINN architecture.
# ------------------------------------------------------------

pattern = re.compile(
    r"from\s+code\.models\.global_kh_pinn\s+"
    r"import\s*(?:\(\s*)?"
    r"GlobalKHPINN"
    r"\s*,?\s*(?:\))?",
    flags=re.MULTILINE,
)

replacement = r'''
from code.models.global_kh_pinn import (
    GlobalKHPINN as _BaseGlobalKHPINN,
)

from code.models.global_kh_pinn_A_corefactor import (
    GlobalKHPINNACoreFactor,
)

def GlobalKHPINN(*args, **kwargs):
    branch = kwargs.get(
        "branch",
        args[0] if args else None,
    )

    if str(branch).upper() == "A":
        return GlobalKHPINNACoreFactor(
            *args,
            **kwargs,
        )

    return _BaseGlobalKHPINN(
        *args,
        **kwargs,
    )
'''

s2, n = pattern.subn(
    replacement,
    s,
    count=1,
)

if n != 1:
    raise RuntimeError(
        "Could not replace GlobalKHPINN import "
        f"uniquely; replacements={n}"
    )

s = s2

dst.write_text(s)

print(
    f"created: {dst}"
)

print(
    "C15a remaining =",
    s.count("C15a"),
)

print(
    "C12d remaining =",
    s.count("C12d"),
)

print(
    "C15b remaining =",
    s.count("C15b"),
)

if "C15a" in s:
    raise RuntimeError(
        "C15a remains in C16 auditor"
    )

if "C12d" in s:
    raise RuntimeError(
        "C12d remains in C16 auditor"
    )

print(
    "C16 auditor isolation: PASS"
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: C16 auditor construction failed."
    exit 1
fi


python -m py_compile \
    code/scripts/learning/c16_full_domain_audit.py

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: C16 auditor compile failed."
    exit 1
fi

echo "C16 auditor compile: PASS"


echo
echo "============================================================"
echo "C16.4 — CREATE TWO-TASK PREFLIGHT"
echo "============================================================"

cat > code/scripts/hpc/C16_PREFLIGHT.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C16_PREF
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C16_PREF_%A_%a.out
#SBATCH --error=results/logs/C16_PREF_%A_%a.err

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
    BRANCH="A"
    BUDGET=30
else
    BRANCH="B"
    BUDGET=9
fi

SEED=12345

echo "============================================================"
echo "C16 FULL-DOMAIN PREFLIGHT"
echo "branch = $BRANCH"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
    code/scripts/learning/c16_full_domain_audit.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000
SLURM


echo
echo "============================================================"
echo "C16.5 — CREATE FINAL 6-RUN ARRAY"
echo "============================================================"

cat > code/scripts/hpc/C16_FULL_DOMAIN_X3.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C16_FULL
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-5
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C16_FULL_%A_%a.out
#SBATCH --error=results/logs/C16_FULL_%A_%a.err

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

    BRANCH="A"
    BUDGET=30
    SEED="${SEEDS[$TASK]}"

else

    BRANCH="B"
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
    code/scripts/learning/c16_full_domain_audit.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000
SLURM


bash -n \
    code/scripts/hpc/C16_PREFLIGHT.slurm

RC1=$?

bash -n \
    code/scripts/hpc/C16_FULL_DOMAIN_X3.slurm

RC2=$?

if [ "$RC1" -ne 0 ] || [ "$RC2" -ne 0 ]; then
    echo "STOP: Slurm syntax check failed."
    exit 1
fi


echo
echo "============================================================"
echo "C16.6 — SUBMIT PREFLIGHT"
echo "============================================================"

RAW_PREF=$(
    sbatch \
        --parsable \
        code/scripts/hpc/C16_PREFLIGHT.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: preflight submission failed."
    exit 1
fi

PREF_JOBID="${RAW_PREF%%;*}"

echo "PREFLIGHT JOBID = $PREF_JOBID"


echo
echo "============================================================"
echo "C16.7 — SUBMIT FINAL ARRAY AFTER PREFLIGHT"
echo "============================================================"

RAW_FULL=$(
    sbatch \
        --parsable \
        --dependency="afterok:${PREF_JOBID}" \
        code/scripts/hpc/C16_FULL_DOMAIN_X3.slurm
)

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: final array submission failed."
    exit 1
fi

FULL_JOBID="${RAW_FULL%%;*}"

echo "FULL JOBID = $FULL_JOBID"

cat > \
results/learning/global_pinn/C16_full_domain_results/C16_JOB_IDS.env <<EOF
export C16_PREF_JOBID="$PREF_JOBID"
export C16_FULL_JOBID="$FULL_JOBID"
EOF

echo
echo "============================================================"
echo "C16 SUBMITTED"
echo "============================================================"

cat \
    results/learning/global_pinn/C16_full_domain_results/C16_JOB_IDS.env

echo

squeue \
    -j "$PREF_JOBID,$FULL_JOBID" \
    -o "%.18i %.18j %.2t %.10M %.6D %R"

exit 0
