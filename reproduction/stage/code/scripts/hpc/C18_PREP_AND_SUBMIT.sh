#!/bin/bash

set -u
set -o pipefail

ROOT="$WORK/Part_III"

cd "$ROOT" || exit 1

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

ASSETS="$ROOT/assets/anchors/C18_strict"
TRAIN="$ROOT/results/learning/global_pinn/C18_strict_train"
AUDIT="$ROOT/results/learning/global_pinn/C18_strict_audit"
META="$ROOT/results/learning/global_pinn/C18_strict_budget_sweep"
LOGS="$ROOT/results/logs"

mkdir -p \
    "$ASSETS" \
    "$TRAIN" \
    "$AUDIT" \
    "$META" \
    "$LOGS"


echo "================================================================"
echo "1) FREEZE NEW C18 ACCEPTANCE RULE"
echo "================================================================"

cat > \
"$META/C18_ACCEPTANCE_RULE.json" <<'JSON'
{
  "stage": "C18_strict_anchor_budget_selection",
  "status": "FROZEN_BEFORE_C18_EVALUATION",

  "spectral_error_definition": "abs(c_pred-c_ref)/abs(c_ref)",

  "spectral_gate": {
    "relative_error_mean_strictly_less_than": 0.02,
    "relative_error_max_strictly_less_than": 0.05
  },

  "A_modal_gate": {
    "p_rel_l2_mean_max": 0.01528879,
    "p_rel_l2_p95_max": 0.02971219,
    "p_rel_l2_max_max": 0.16429592,
    "overlap_min_strictly_greater_than": 0.99,
    "n_ci_negative": 0
  },

  "B_modal_gate": {
    "p_rel_l2_mean_max": 0.114500,
    "p_rel_l2_p95_max": 0.198526,
    "p_rel_l2_max_max": 0.283094,
    "overlap_min_min": 0.979908,
    "n_ci_negative": "diagnostic_only"
  },

  "three_seed_rule": "all 3 seeds must pass independently",

  "budgets": {
    "A": [25,26,27,28,29,30,31,32,33,34,35],
    "B": [5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
  },

  "seeds": [12345,23456,34567]
}
JSON

cat \
    "$META/C18_ACCEPTANCE_RULE.json"


echo
echo "================================================================"
echo "2) BUILD NESTED C18 DATASETS FROM FROZEN C12b ORDER"
echo "================================================================"

python - <<'PY'
from pathlib import Path

import pandas as pd


ROOT = Path(".")

OUT = (
    ROOT
    / "assets/anchors/C18_strict"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

ORDER_PATH = (
    ROOT
    / "results/learning/anchor_design"
    / "C12b/C12B_ANCHOR_ORDER.csv"
)

FULL_PATHS = {
    "A": (
        ROOT
        / "assets/anchors/C16_v4_full_domain"
        / "C12D_EVAL_A_N030.csv"
    ),

    "B": (
        ROOT
        / "assets/anchors/C16_v4_full_domain"
        / "C12D_EVAL_B_N009.csv"
    ),
}

MASTER_ANCHORS = {
    "A": (
        ROOT
        / "assets/anchors/C12d"
        / "C12D_ANCHORS_A_N048.csv"
    ),

    "B": (
        ROOT
        / "assets/anchors/C12d"
        / "C12D_ANCHORS_B_N032.csv"
    ),
}

EVAL_TEMPLATES = {
    "A": (
        ROOT
        / "assets/anchors/C12d"
        / "C12D_EVAL_A_N032.csv"
    ),

    "B": (
        ROOT
        / "assets/anchors/C12d"
        / "C12D_EVAL_B_N016.csv"
    ),
}

BUDGETS = {
    "A": list(
        range(
            25,
            36,
        )
    ),

    "B": list(
        range(
            5,
            21,
        )
    ),
}

EXPECTED = {
    "A": 3809,
    "B": 5403,
}


for p in [
    ORDER_PATH,
    *FULL_PATHS.values(),
    *MASTER_ANCHORS.values(),
    *EVAL_TEMPLATES.values(),
]:
    if not p.exists():
        raise FileNotFoundError(p)


order = pd.read_csv(
    ORDER_PATH,
    low_memory=False,
)


manifest = []


for branch in [
    "A",
    "B",
]:

    print()
    print("=" * 100)
    print(
        f"BRANCH {branch}"
    )
    print("=" * 100)

    o = (
        order[
            order["branch"]
            .astype(str)
            == branch
        ]
        .sort_values(
            "anchor_order"
        )
        .reset_index(
            drop=True
        )
    )

    if len(o) < max(
        BUDGETS[branch]
    ):
        raise RuntimeError(
            f"{branch}: C12b order "
            "does not contain enough anchors"
        )

    full = pd.read_csv(
        FULL_PATHS[branch],
        low_memory=False,
    )

    master = pd.read_csv(
        MASTER_ANCHORS[branch],
        low_memory=False,
    )

    eval_cols = list(
        pd.read_csv(
            EVAL_TEMPLATES[branch],
            nrows=0,
        ).columns
    )

    if len(full) != EXPECTED[branch]:
        raise RuntimeError(
            f"{branch}: expected "
            f"{EXPECTED[branch]} full points, "
            f"got {len(full)}"
        )

    if full[
        "global_index"
    ].duplicated().any():
        raise RuntimeError(
            f"{branch}: duplicate gid "
            "in full support"
        )

    if master[
        "global_index"
    ].duplicated().any():
        raise RuntimeError(
            f"{branch}: duplicate gid "
            "in master anchors"
        )

    master_lookup = (
        master
        .set_index(
            "global_index",
            drop=False,
        )
    )

    full_ids = set(
        full[
            "global_index"
        ].astype(int)
    )

    previous = []

    for budget in BUDGETS[branch]:

        gids = (
            o
            .head(budget)[
                "global_index"
            ]
            .astype(int)
            .tolist()
        )

        if previous:

            if gids[:len(previous)] != previous:
                raise RuntimeError(
                    f"{branch} N={budget}: "
                    "nested order broken"
                )

        previous = gids.copy()

        missing_master = [
            gid
            for gid in gids
            if gid not in master_lookup.index
        ]

        if missing_master:
            raise RuntimeError(
                f"{branch} N={budget}: "
                f"anchors absent from master: "
                f"{missing_master}"
            )

        missing_support = [
            gid
            for gid in gids
            if gid not in full_ids
        ]

        if missing_support:
            raise RuntimeError(
                f"{branch} N={budget}: "
                f"anchors absent from full support: "
                f"{missing_support}"
            )

        anchors = (
            master_lookup
            .loc[gids]
            .reset_index(
                drop=True
            )
        )

        holdout = (
            full[
                ~full[
                    "global_index"
                ]
                .astype(int)
                .isin(gids)
            ]
            .loc[
                :,
                eval_cols,
            ]
            .copy()
        )

        if len(anchors) != budget:
            raise RuntimeError(
                f"{branch} N={budget}: "
                "wrong anchor count"
            )

        if len(holdout) != (
            EXPECTED[branch]
            - budget
        ):
            raise RuntimeError(
                f"{branch} N={budget}: "
                "wrong holdout count"
            )

        overlap = (
            set(
                anchors[
                    "global_index"
                ].astype(int)
            )
            &
            set(
                holdout[
                    "global_index"
                ].astype(int)
            )
        )

        if overlap:
            raise RuntimeError(
                f"{branch} N={budget}: "
                "anchor/eval leakage"
            )

        ap = (
            OUT
            / (
                f"C12D_ANCHORS_{branch}_"
                f"N{budget:03d}.csv"
            )
        )

        ep = (
            OUT
            / (
                f"C12D_EVAL_{branch}_"
                f"N{budget:03d}.csv"
            )
        )

        anchors.to_csv(
            ap,
            index=False,
        )

        holdout.to_csv(
            ep,
            index=False,
        )

        manifest.append(
            {
                "branch": branch,
                "budget": budget,
                "n_anchors":
                    len(anchors),
                "n_holdout":
                    len(holdout),
                "first_gid":
                    gids[0],
                "last_gid":
                    gids[-1],
            }
        )

        print(
            f"{branch} N={budget:03d}: "
            f"anchors={len(anchors)} "
            f"holdout={len(holdout)} "
            "PASS"
        )


pd.DataFrame(
    manifest
).to_csv(
    OUT
    / "C18_DATASET_MANIFEST.csv",
    index=False,
)


print()
print("=" * 100)
print(
    "C18 DATASETS: PASS"
)
print("=" * 100)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: dataset construction failed."
    echo "NO JOB SUBMITTED."
    exit 1
fi


echo
echo "================================================================"
echo "3) DISCOVER THE EXACT VALIDATED A TRAINER + COPY BOTH TRAINERS"
echo "================================================================"

python - <<'PY'
from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(".")

SCRIPTS = (
    ROOT
    / "code/scripts/learning"
)

A_STAGE = (
    ROOT
    / "results/learning/global_pinn"
    / "C16_checkpoints"
    / "A_N030_seed12345_steps10000"
)

B_SOURCE = (
    SCRIPTS
    / "c15a_train_B_fine_budget.py"
)


if not A_STAGE.exists():
    raise FileNotFoundError(
        A_STAGE
    )

if not B_SOURCE.exists():
    raise FileNotFoundError(
        B_SOURCE
    )


A_SOURCE_RUN = (
    A_STAGE.resolve()
)

A_CAMPAIGN = (
    A_SOURCE_RUN
    .parent
    .name
)


print(
    "A30 original run =",
    A_SOURCE_RUN,
)

print(
    "A source campaign =",
    A_CAMPAIGN,
)


# ------------------------------------------------------------
# Find the actual trainer that produced the frozen A run.
# ------------------------------------------------------------

scored = []


for p in sorted(
    SCRIPTS.glob("*.py")
):

    try:
        s = p.read_text()
    except Exception:
        continue

    low = s.lower()
    name = p.name.lower()

    if "--budget" not in s:
        continue

    if "--seed" not in s:
        continue

    if "checkpoint.pt" not in s:
        continue

    if not (
        "optim" in low
        or "adam" in low
    ):
        continue

    score = 0

    if A_CAMPAIGN in s:
        score += 100

    if (
        "GlobalKHPINNACoreFactor"
        in s
    ):
        score += 80

    if "core_scale" in s:
        score += 30

    if "train" in name:
        score += 20

    if "audit" in name:
        score -= 100

    scored.append(
        (
            score,
            p,
        )
    )


if not scored:
    raise RuntimeError(
        "Cannot find validated A trainer."
    )


scored.sort(
    key=lambda x: (
        -x[0],
        str(x[1]),
    )
)


print()
print(
    "A TRAINER CANDIDATES"
)

for score, p in scored:
    print(
        f"score={score:4d}  {p}"
    )


best_score = scored[0][0]

best = [
    p
    for score, p in scored
    if score == best_score
]


if len(best) != 1:
    raise RuntimeError(
        "A trainer discovery is ambiguous. "
        f"Candidates={best}"
    )


A_SOURCE = best[0]


print()
print(
    "SELECTED A TRAINER =",
    A_SOURCE,
)

print(
    "SELECTED B TRAINER =",
    B_SOURCE,
)


def patch_trainer(
    source,
    destination,
    source_campaign,
    branch,
):

    s = source.read_text()

    # --------------------------------------------------------
    # New output directory.
    # Never write into the frozen old campaign.
    # --------------------------------------------------------

    s = s.replace(
        source_campaign,
        "C18_strict_train",
    )

    # --------------------------------------------------------
    # New C18 datasets.
    # Handle both:
    #
    # "assets/anchors/C12d"
    #
    # and:
    #
    # "assets/anchors" / "C12d"
    # --------------------------------------------------------

    for old in [
        "assets/anchors/C12d",
        "assets/anchors/C15_clean",
        "assets/anchors/C15",
    ]:
        s = s.replace(
            old,
            "assets/anchors/C18_strict",
        )

    s = re.sub(
        r'(["\']assets/anchors["\']\s*/\s*["\'])'
        r'(?:C12d|C15_clean|C15)'
        r'(["\'])',
        r'\1C18_strict\2',
        s,
    )

    # --------------------------------------------------------
    # Broaden only copied budget-range guards if present.
    # --------------------------------------------------------

    if branch == "A":

        replacements = {
            "range(24, 33)":
                "range(25, 36)",

            "range(24,33)":
                "range(25,36)",

            "range(25, 33)":
                "range(25, 36)",

            "range(25,33)":
                "range(25,36)",
        }

    else:

        replacements = {
            "range(8, 16)":
                "range(5, 21)",

            "range(8,16)":
                "range(5,21)",

            "range(8, 17)":
                "range(5, 21)",

            "range(8,17)":
                "range(5,21)",
        }

    for old, new in replacements.items():
        s = s.replace(
            old,
            new,
        )

    destination.write_text(
        s
    )


A_DEST = (
    SCRIPTS
    / "c18_train_A_strict.py"
)

B_DEST = (
    SCRIPTS
    / "c18_train_B_strict.py"
)


patch_trainer(
    A_SOURCE,
    A_DEST,
    A_CAMPAIGN,
    "A",
)

patch_trainer(
    B_SOURCE,
    B_DEST,
    "C15a",
    "B",
)


for p in [
    A_DEST,
    B_DEST,
]:

    subprocess.run(
        [
            sys.executable,
            "-m",
            "py_compile",
            str(p),
        ],
        check=True,
    )

    help_run = subprocess.run(
        [
            sys.executable,
            str(p),
            "--help",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )

    help_text = (
        help_run.stdout
    )

    for required in [
        "--budget",
        "--seed",
        "--steps",
    ]:
        if required not in help_text:
            raise RuntimeError(
                f"{p}: missing required "
                f"CLI option {required}"
            )

    source = p.read_text()

    if (
        "C18_strict_train"
        not in source
    ):
        raise RuntimeError(
            f"{p}: C18 output root "
            "was not patched"
        )

    if (
        "C18_strict"
        not in source
    ):
        raise RuntimeError(
            f"{p}: C18 asset root "
            "was not patched"
        )

    print()
    print(
        f"{p}: COMPILE/API/PATH CHECK PASS"
    )


print()
print(
    "TRAINER PREPARATION: PASS"
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: trainer preparation failed."
    echo "NO JOB SUBMITTED."
    exit 1
fi


echo
echo "================================================================"
echo "4) BUILD C18 FULL-DOMAIN AUDITOR"
echo "================================================================"

python - <<'PY'
from pathlib import Path


src = Path(
    "code/scripts/learning/"
    "c16_v5_audit_impl.py"
)

dst = Path(
    "code/scripts/learning/"
    "c18_strict_audit_impl.py"
)


if not src.exists():
    raise FileNotFoundError(
        src
    )


s = src.read_text()

s = s.replace(
    "C16_checkpoints",
    "C18_strict_train",
)

s = s.replace(
    "C16_v5_full_domain_results",
    "C18_strict_audit",
)


dst.write_text(
    s
)


print(
    "created:",
    dst,
)
PY

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: auditor implementation creation failed."
    exit 1
fi


cat > \
code/scripts/learning/c18_strict_full_domain_audit.py <<'PY'
#!/usr/bin/env python3

from pathlib import Path
import runpy
import sys
import re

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
    / "c18_strict_audit_impl.py"
)

FULL = {
    "A": (
        ROOT
        / "assets/anchors/C16_v4_full_domain"
        / "C12D_EVAL_A_N030.csv"
    ),

    "B": (
        ROOT
        / "assets/anchors/C16_v4_full_domain"
        / "C12D_EVAL_B_N009.csv"
    ),
}

EXPECTED = {
    "A": 3809,
    "B": 5403,
}


# ============================================================
# Architecture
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

        kw = dict(
            kwargs
        )

        kw["core_scale"] = 1.0

        return GlobalKHPINNACoreFactor(
            *args,
            **kw,
        )

    return OriginalGlobalKHPINN(
        *args,
        **kwargs,
    )


base_model.GlobalKHPINN = (
    FinalGlobalKHPINN
)


# ============================================================
# Full-domain evaluation redirect
# ============================================================

_original_read_csv = (
    pd.read_csv
)


def c18_read_csv(
    path,
    *args,
    **kwargs,
):

    if isinstance(
        path,
        (str, Path),
    ):

        p = Path(path)

        m = re.fullmatch(
            r"C12D_EVAL_([AB])_N\d{3}\.csv",
            p.name,
        )

        if m:

            branch = (
                m.group(1)
            )

            target = (
                FULL[branch]
            )

            df = _original_read_csv(
                target,
                *args,
                **kwargs,
            )

            if len(df) != EXPECTED[
                branch
            ]:
                raise RuntimeError(
                    f"{branch}: full-domain "
                    "row-count mismatch"
                )

            print(
                "[C18 FULL DOMAIN]",
                p.name,
                "->",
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


pd.read_csv = (
    c18_read_csv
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
    code/scripts/learning/c18_strict_audit_impl.py \
    code/scripts/learning/c18_strict_full_domain_audit.py

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: C18 audit compile failed."
    exit 1
fi


echo
echo "================================================================"
echo "5) CREATE 81-TASK TRAIN + FULL-DOMAIN AUDIT ARRAY"
echo "================================================================"

cat > code/scripts/hpc/C18_STRICT_SWEEP.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C18_STRICT
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-80
#SBATCH --time=20:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C18_STRICT_%A_%a.out
#SBATCH --error=results/logs/C18_STRICT_%A_%a.err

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


# ============================================================
# TASK MAP
#
# 0..32  : A25..A35 × 3 seeds
# 33..80 : B05..B20 × 3 seeds
# ============================================================

if [ "$TASK" -lt 33 ]; then

    BRANCH=A

    LOCAL="$TASK"

    BUDGET_INDEX=$(( LOCAL / 3 ))
    SEED_INDEX=$(( LOCAL % 3 ))

    BUDGET=$(( 25 + BUDGET_INDEX ))

    TRAINER="code/scripts/learning/c18_train_A_strict.py"

else

    BRANCH=B

    LOCAL=$(( TASK - 33 ))

    BUDGET_INDEX=$(( LOCAL / 3 ))
    SEED_INDEX=$(( LOCAL % 3 ))

    BUDGET=$(( 5 + BUDGET_INDEX ))

    TRAINER="code/scripts/learning/c18_train_B_strict.py"

fi


SEED="${SEEDS[$SEED_INDEX]}"

RUN="$(
    printf \
      "%s_N%03d_seed%d_steps10000" \
      "$BRANCH" \
      "$BUDGET" \
      "$SEED"
)"


echo "============================================================"
echo "C18 STRICT ANCHOR SWEEP"
echo "task    = $TASK"
echo "branch  = $BRANCH"
echo "budget  = $BUDGET"
echo "seed    = $SEED"
echo "run     = $RUN"
echo "trainer = $TRAINER"
echo "============================================================"


# ============================================================
# TRAIN FROM SCRATCH
# ============================================================

HELP="$(
    python "$TRAINER" --help 2>&1
)"

CMD=(
    python
    "$TRAINER"
    --budget "$BUDGET"
    --seed "$SEED"
    --steps 10000
)


if printf '%s\n' "$HELP" \
    | grep -q -- '--device'
then
    CMD+=(
        --device cuda
    )
fi


if [ "$BRANCH" = "A" ] \
   && printf '%s\n' "$HELP" \
      | grep -q -- '--core-scale'
then
    CMD+=(
        --core-scale 1.0
    )
fi


echo
echo "TRAIN COMMAND:"
printf ' %q' "${CMD[@]}"
echo
echo


"${CMD[@]}"


CKPT="results/learning/global_pinn/C18_strict_train/${RUN}/checkpoint.pt"


if [ ! -f "$CKPT" ]; then

    echo
    echo "ERROR: expected checkpoint missing:"
    echo "$CKPT"

    exit 1
fi


echo
echo "TRAINING COMPLETE:"
echo "$CKPT"


# ============================================================
# IMMEDIATE FULL-DOMAIN AUDIT
# ============================================================

echo
echo "============================================================"
echo "FULL-DOMAIN AUDIT"
echo "============================================================"


python \
    code/scripts/learning/c18_strict_full_domain_audit.py \
    --branch "$BRANCH" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --steps 10000


POINTWISE="results/learning/global_pinn/C18_strict_audit/${RUN}/pointwise.csv"


if [ ! -f "$POINTWISE" ]; then

    echo
    echo "ERROR: pointwise audit missing:"
    echo "$POINTWISE"

    exit 1
fi


echo
echo "============================================================"
echo "TASK COMPLETE"
echo "$RUN"
echo "============================================================"
SLURM


bash -n \
    code/scripts/hpc/C18_STRICT_SWEEP.slurm

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: Slurm syntax check failed."
    echo "NO JOB SUBMITTED."
    exit 1
fi


echo
echo "================================================================"
echo "6) SUBMIT C18"
echo "================================================================"

RAW="$(
    sbatch \
        --parsable \
        code/scripts/hpc/C18_STRICT_SWEEP.slurm
)"

RC=$?

if [ "$RC" -ne 0 ]; then
    echo "STOP: sbatch failed."
    exit 1
fi

JOBID="${RAW%%;*}"


cat > \
"$META/C18_JOB_IDS.env" <<EOF
export C18_JOBID="$JOBID"
EOF


echo
echo "C18 JOBID = $JOBID"

squeue \
    -j "$JOBID" \
    -o "%.18i %.18j %.2t %.10M %.12l %.45R"

exit 0
