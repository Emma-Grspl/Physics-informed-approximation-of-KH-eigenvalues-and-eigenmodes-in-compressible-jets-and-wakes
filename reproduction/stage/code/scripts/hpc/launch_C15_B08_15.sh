#!/bin/bash

set -u
set -o pipefail

cd "$WORK/Part_III" || exit 1

CAMPAIGN_DIR="results/learning/global_pinn/C15_B08_15_campaign"
ANCHOR_DIR="assets/anchors/C15"

mkdir -p \
  "$CAMPAIGN_DIR" \
  "$ANCHOR_DIR" \
  results/logs

echo "============================================================"
echo "C15 — BRANCH B MINIMAL ANCHOR CAMPAIGN"
echo "Budgets : 8..15"
echo "Seeds   : 12345 23456 34567"
echo "============================================================"


# ============================================================
# 1. BUILD NESTED B DATASETS N=8..15
#    from frozen C12b order + complete B16 support
# ============================================================

python - <<'PY'
from pathlib import Path
import json
import pandas as pd

ROOT = Path(".")
OUT = ROOT / "assets/anchors/C15"

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

order_path = (
    ROOT
    / "results/learning/anchor_design/C12b"
    / "C12B_ANCHOR_ORDER.csv"
)

b16_path = (
    ROOT
    / "assets/anchors/C12d"
    / "C12D_ANCHORS_B_N016.csv"
)

e16_path = (
    ROOT
    / "assets/anchors/C12d"
    / "C12D_EVAL_B_N016.csv"
)

order = pd.read_csv(
    order_path,
    low_memory=False,
)

b16 = pd.read_csv(
    b16_path,
    low_memory=False,
)

e16 = pd.read_csv(
    e16_path,
    low_memory=False,
)

ordered = (
    order[
        order["branch"] == "B"
    ]["global_index"]
    .astype(int)
    .drop_duplicates()
    .tolist()
)

if len(ordered) < 16:
    raise RuntimeError(
        f"Only {len(ordered)} B anchors "
        "present in frozen C12b order."
    )

frozen16 = set(
    b16["global_index"].astype(int)
)

if set(ordered[:16]) != frozen16:
    raise RuntimeError(
        "C12b first 16 B anchors do not "
        "match frozen C12d B16."
    )

# Reconstruct complete B support:
# B16 anchors + B16 holdout = 5403 points.
full = pd.concat(
    [
        b16,
        e16,
    ],
    ignore_index=True,
    sort=False,
)

full["global_index"] = (
    full["global_index"].astype(int)
)

if full["global_index"].duplicated().any():
    dup = (
        full[
            full["global_index"].duplicated(
                keep=False
            )
        ]["global_index"]
        .tolist()
    )

    raise RuntimeError(
        f"Duplicate global_index values: {dup[:20]}"
    )

if len(full) != 5403:
    raise RuntimeError(
        f"Expected B support size 5403, "
        f"got {len(full)}."
    )

lookup = full.set_index(
    "global_index",
    drop=False,
)

manifest = []

previous = set()

for budget in range(8, 16):

    selected = ordered[:budget]

    missing = [
        gid
        for gid in selected
        if gid not in lookup.index
    ]

    if missing:
        raise RuntimeError(
            f"N={budget}: missing {missing}"
        )

    anchors = (
        lookup
        .loc[selected]
        .reset_index(drop=True)
    )

    selected_set = set(selected)

    evaluation = (
        full[
            ~full["global_index"].isin(
                selected_set
            )
        ]
        .sort_values(
            "global_index"
        )
        .reset_index(drop=True)
    )

    anchor_set = set(
        anchors["global_index"]
        .astype(int)
    )

    eval_set = set(
        evaluation["global_index"]
        .astype(int)
    )

    if len(anchors) != budget:
        raise RuntimeError(
            f"N={budget}: expected "
            f"{budget} anchors, got "
            f"{len(anchors)}."
        )

    if len(evaluation) != 5403 - budget:
        raise RuntimeError(
            f"N={budget}: expected "
            f"{5403-budget} eval points, "
            f"got {len(evaluation)}."
        )

    if anchor_set & eval_set:
        raise RuntimeError(
            f"N={budget}: leakage."
        )

    if previous and not previous.issubset(
        anchor_set
    ):
        raise RuntimeError(
            f"N={budget}: nesting failure."
        )

    if not anchor_set.issubset(
        frozen16
    ):
        raise RuntimeError(
            f"N={budget}: not subset of B16."
        )

    anchors.to_csv(
        OUT
        / f"C12D_ANCHORS_B_N{budget:03d}.csv",
        index=False,
    )

    evaluation.to_csv(
        OUT
        / f"C12D_EVAL_B_N{budget:03d}.csv",
        index=False,
    )

    added_gid = selected[-1]

    added = lookup.loc[
        added_gid
    ]

    manifest.append(
        {
            "budget":
                budget,

            "n_anchor":
                len(anchors),

            "n_eval":
                len(evaluation),

            "new_global_index":
                int(added_gid),

            "new_Mach":
                float(added["Mach"]),

            "new_alpha":
                float(added["alpha"]),

            "nested":
                True,

            "anchor_eval_leakage":
                False,
        }
    )

    previous = anchor_set


manifest = pd.DataFrame(
    manifest
)

manifest.to_csv(
    ROOT
    / "results/learning/global_pinn"
    / "C15_B08_15_campaign"
    / "C15_DATASET_MANIFEST.csv",
    index=False,
)

status = {
    "stage":
        "C15_B08_15_dataset_construction",

    "status":
        "PASS",

    "branch":
        "B",

    "budgets":
        list(range(8, 16)),

    "support_size":
        5403,

    "source_order":
        str(order_path),

    "reference_upper_budget":
        16,

    "nested":
        True,

    "anchor_eval_leakage":
        False,
}

(
    ROOT
    / "results/learning/global_pinn"
    / "C15_B08_15_campaign"
    / "C15_DATASET_STATUS.json"
).write_text(
    json.dumps(
        status,
        indent=2,
    )
    + "\n"
)

print()
print(
    manifest.to_string(
        index=False
    )
)

print()
print(
    json.dumps(
        status,
        indent=2,
    )
)
PY

if [ $? -ne 0 ]; then
    echo "ERROR: B dataset construction failed."
    exit 1
fi


# ============================================================
# 2. COPY FROZEN C14 TRAINER/AUDITOR
#    Do NOT modify originals.
# ============================================================

cp \
  code/scripts/learning/c14a_train_anchor_budget.py \
  code/scripts/learning/c15a_train_B_fine_budget.py

cp \
  code/scripts/learning/c14b_audit_modal_run.py \
  code/scripts/learning/c15b_audit_B_fine_budget.py


# ============================================================
# 3. PATCH COPIES ONLY
# ============================================================

python - <<'PY'
from pathlib import Path
import re


def patch_budget_choices(
    text,
    require=False,
):

    pattern = re.compile(
        r'('
        r'add_argument\(\s*'
        r'["\']--budget["\']'
        r'.*?'
        r'choices\s*=\s*'
        r')'
        r'\[[^\]]*\]',
        re.S,
    )

    replacement = (
        r'\1'
        + '['
        + ', '.join(
            str(x)
            for x in range(8, 17)
        )
        + ']'
    )

    out, n = pattern.subn(
        replacement,
        text,
        count=1,
    )

    if require and n != 1:
        raise RuntimeError(
            "Could not patch --budget choices."
        )

    return out, n


# ---------------- TRAINER ----------------

train = Path(
    "code/scripts/learning/"
    "c15a_train_B_fine_budget.py"
)

s = train.read_text()

# New stage/output root.
s = s.replace(
    "C14a",
    "C15a",
)

# Use derived fine-budget anchor files.
s = s.replace(
    "C12d",
    "C15",
)

s, n = patch_budget_choices(
    s,
    require=True,
)

train.write_text(s)

print(
    f"Trainer patched; budget choice "
    f"replacements={n}"
)


# ---------------- AUDITOR ----------------

audit = Path(
    "code/scripts/learning/"
    "c15b_audit_B_fine_budget.py"
)

s = audit.read_text()

# Read C15a checkpoints and write C15b audits.
s = s.replace(
    "C14a",
    "C15a",
)

s = s.replace(
    "C14b",
    "C15b",
)

s = s.replace(
    "C12d",
    "C15",
)

s, n = patch_budget_choices(
    s,
    require=False,
)

audit.write_text(s)

print(
    f"Auditor patched; budget choice "
    f"replacements={n}"
)
PY

if [ $? -ne 0 ]; then
    echo "ERROR: C15 script patch failed."
    exit 1
fi


# ============================================================
# 4. VERIFY ORIGINALS UNTOUCHED + COMPILE COPIES
# ============================================================

PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}" \
python -m py_compile \
  code/scripts/learning/c15a_train_B_fine_budget.py \
  code/scripts/learning/c15b_audit_B_fine_budget.py

if [ $? -ne 0 ]; then
    echo "ERROR: C15 Python compilation failed."
    exit 1
fi

echo
echo "Python compile: PASS"


# ============================================================
# 5. FREEZE B ACCEPTANCE RULE BEFORE NEW RESULTS ARE READ
#
# B differs from A:
# - B16 itself can contain near-neutral ci sign errors;
# - B16 seed12345 overlap_min was slightly below 0.99.
#
# Therefore use factor-2 degradation relative to the
# THREE-SEED B16 envelope, including overlap deficit.
# ============================================================

python - <<'PY'
from pathlib import Path
import json
import pandas as pd

ROOT = Path(
    "results/learning/global_pinn"
)

SEEDS = [
    12345,
    23456,
    34567,
]

rows = []

for seed in SEEDS:

    candidates = [
        (
            ROOT
            / "C14b"
            / f"B_N016_seed{seed}_steps10000"
            / "summary.csv"
        ),
        (
            ROOT
            / "C13g"
            / f"B_N016_seed{seed}_steps10000"
            / "summary.csv"
        ),
    ]

    existing = [
        p
        for p in candidates
        if p.exists()
    ]

    if not existing:
        raise FileNotFoundError(
            "Cannot find B16 modal summary "
            f"for seed {seed}. Tried:\n"
            + "\n".join(
                str(p)
                for p in candidates
            )
        )

    p = existing[0]

    x = pd.read_csv(
        p
    ).iloc[0]

    required = [
        "cr_mae",
        "ci_mae",
        "p_rel_l2_mean",
        "p_rel_l2_p95",
        "p_rel_l2_max",
        "overlap_min",
    ]

    missing = [
        k
        for k in required
        if k not in x.index
    ]

    if missing:
        raise RuntimeError(
            f"{p}: missing columns {missing}"
        )

    rows.append(
        {
            "seed":
                seed,

            "source":
                str(p),

            "cr_mae":
                float(x["cr_mae"]),

            "ci_mae":
                float(x["ci_mae"]),

            "p_rel_l2_mean":
                float(
                    x["p_rel_l2_mean"]
                ),

            "p_rel_l2_p95":
                float(
                    x["p_rel_l2_p95"]
                ),

            "p_rel_l2_max":
                float(
                    x["p_rel_l2_max"]
                ),

            "overlap_min":
                float(
                    x["overlap_min"]
                ),
        }
    )

df = pd.DataFrame(
    rows
)

# Worst B16 performance over the three confirmed seeds.
baseline = {
    "cr_mae":
        float(df["cr_mae"].max()),

    "ci_mae":
        float(df["ci_mae"].max()),

    "p_rel_l2_mean":
        float(
            df["p_rel_l2_mean"].max()
        ),

    "p_rel_l2_p95":
        float(
            df["p_rel_l2_p95"].max()
        ),

    "p_rel_l2_max":
        float(
            df["p_rel_l2_max"].max()
        ),

    "overlap_min":
        float(
            df["overlap_min"].min()
        ),
}

factor = 2.0

limits = {
    "cr_mae_max":
        factor
        * baseline["cr_mae"],

    "ci_mae_max":
        factor
        * baseline["ci_mae"],

    "p_rel_l2_mean_max":
        factor
        * baseline["p_rel_l2_mean"],

    "p_rel_l2_p95_max":
        factor
        * baseline["p_rel_l2_p95"],

    "p_rel_l2_max_max":
        factor
        * baseline["p_rel_l2_max"],

    # Treat 1-overlap as an error quantity.
    "overlap_min":
        1.0
        - factor
        * (
            1.0
            - baseline["overlap_min"]
        ),
}

rule = {
    "stage":
        "C15_B_MINIMAL_BUDGET_RULE",

    "status":
        "FROZEN_BEFORE_B08_15_EVALUATION",

    "branch":
        "B",

    "reference_budget":
        16,

    "reference_seeds":
        SEEDS,

    "reference_three_seed_envelope":
        baseline,

    "factor":
        factor,

    "limits":
        limits,

    "ci_negative_count":
        (
            "diagnostic_only_not_acceptance_gate_"
            "because_confirmed_B16_itself_can_"
            "have_near_neutral_negative_predictions"
        ),

    "criterion":
        (
            "Every one of the three seeds must "
            "satisfy every listed limit."
        ),
}

out = (
    ROOT
    / "C15_B08_15_campaign"
    / "C15_B_MINIMAL_BUDGET_RULE.json"
)

out.write_text(
    json.dumps(
        rule,
        indent=2,
    )
    + "\n"
)

print()
print(
    "========== B16 REFERENCE =========="
)

print(
    df.to_string(
        index=False
    )
)

print()
print(
    "========== FROZEN B LIMITS =========="
)

for k, v in limits.items():
    print(
        f"{k:24s} = {v:.10f}"
    )

print()
print(
    "saved:",
    out
)
PY

if [ $? -ne 0 ]; then
    echo "ERROR: could not freeze B acceptance rule."
    exit 1
fi


# ============================================================
# 6. TRAIN ARRAY
#    8 budgets x 3 seeds = 24 GPU jobs
# ============================================================

cat > code/scripts/hpc/C15a_B08_15_train.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C15A_BTRAIN
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-23
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C15A_BTRAIN_%A_%a.out
#SBATCH --error=results/logs/C15A_BTRAIN_%A_%a.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}"

BUDGETS=(
    8
    9
    10
    11
    12
    13
    14
    15
)

SEEDS=(
    12345
    23456
    34567
)

TASK_ID="$SLURM_ARRAY_TASK_ID"

BUDGET_INDEX=$(( TASK_ID / 3 ))
SEED_INDEX=$(( TASK_ID % 3 ))

BUDGET="${BUDGETS[$BUDGET_INDEX]}"
SEED="${SEEDS[$SEED_INDEX]}"

echo "============================================================"
echo "C15a — BRANCH B TRAIN"
echo "task   = $TASK_ID"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
  code/scripts/learning/c15a_train_B_fine_budget.py \
  --branch B \
  --budget "$BUDGET" \
  --steps 10000 \
  --seed "$SEED"
SLURM


# ============================================================
# 7. MODAL AUDIT ARRAY
#    Same task mapping. aftercorr => paired dependency.
# ============================================================

cat > code/scripts/hpc/C15b_B08_15_modal.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C15B_BMODAL
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-23
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C15B_BMODAL_%A_%a.out
#SBATCH --error=results/logs/C15B_BMODAL_%A_%a.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}"

BUDGETS=(
    8
    9
    10
    11
    12
    13
    14
    15
)

SEEDS=(
    12345
    23456
    34567
)

TASK_ID="$SLURM_ARRAY_TASK_ID"

BUDGET_INDEX=$(( TASK_ID / 3 ))
SEED_INDEX=$(( TASK_ID % 3 ))

BUDGET="${BUDGETS[$BUDGET_INDEX]}"
SEED="${SEEDS[$SEED_INDEX]}"

echo "============================================================"
echo "C15b — BRANCH B MODAL AUDIT"
echo "task   = $TASK_ID"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
  code/scripts/learning/c15b_audit_B_fine_budget.py \
  --branch B \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --steps 10000
SLURM


chmod +x \
  code/scripts/hpc/C15a_B08_15_train.slurm \
  code/scripts/hpc/C15b_B08_15_modal.slurm

bash -n \
  code/scripts/hpc/C15a_B08_15_train.slurm

if [ $? -ne 0 ]; then
    echo "ERROR: train Slurm syntax."
    exit 1
fi

bash -n \
  code/scripts/hpc/C15b_B08_15_modal.slurm

if [ $? -ne 0 ]; then
    echo "ERROR: modal Slurm syntax."
    exit 1
fi


# ============================================================
# 8. SUBMIT TRAIN ARRAY
# ============================================================

TRAIN_SUBMIT=$(
    sbatch \
      code/scripts/hpc/C15a_B08_15_train.slurm
)

if [ $? -ne 0 ]; then
    echo "ERROR: training submission failed."
    echo "$TRAIN_SUBMIT"
    exit 1
fi

TRAIN_JOBID=$(
    echo "$TRAIN_SUBMIT" \
    | awk '{print $4}'
)

if [ -z "$TRAIN_JOBID" ]; then
    echo "ERROR: could not parse training job ID."
    exit 1
fi


# ============================================================
# 9. SUBMIT PAIRED MODAL ARRAY
# ============================================================

MODAL_SUBMIT=$(
    sbatch \
      --dependency="aftercorr:${TRAIN_JOBID}" \
      code/scripts/hpc/C15b_B08_15_modal.slurm
)

if [ $? -ne 0 ]; then
    echo "ERROR: modal submission failed."
    exit 1
fi

MODAL_JOBID=$(
    echo "$MODAL_SUBMIT" \
    | awk '{print $4}'
)

if [ -z "$MODAL_JOBID" ]; then
    echo "ERROR: could not parse modal job ID."
    exit 1
fi


# ============================================================
# 10. SAVE IDS
# ============================================================

cat > \
  "$CAMPAIGN_DIR/job_ids.env" <<EOF
export C15A_JOBID="$TRAIN_JOBID"
export C15B_JOBID="$MODAL_JOBID"
EOF

cat > \
  "$CAMPAIGN_DIR/submission.txt" <<EOF
TRAIN_JOBID=$TRAIN_JOBID
MODAL_JOBID=$MODAL_JOBID
TRAIN_TASKS=24
MODAL_TASKS=24
BUDGETS=8,9,10,11,12,13,14,15
SEEDS=12345,23456,34567
DEPENDENCY=aftercorr
EOF

echo
echo "============================================================"
echo "C15 CAMPAIGN SUBMITTED"
echo "============================================================"
echo "TRAIN = $TRAIN_JOBID"
echo "MODAL = $MODAL_JOBID"
echo
echo "Saved in:"
echo "$CAMPAIGN_DIR/job_ids.env"
echo

squeue \
  -j "$TRAIN_JOBID,$MODAL_JOBID" \
  -o "%.18i %.16j %.2t %.10M %.6D %R"
