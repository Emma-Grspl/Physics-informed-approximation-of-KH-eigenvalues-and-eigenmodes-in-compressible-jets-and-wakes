#!/bin/bash

set -u
set -o pipefail

cd "$WORK/Part_III" || exit 1

CAMPAIGN_DIR="results/learning/global_pinn/C14yz_A25_31_campaign"

mkdir -p \
  "$CAMPAIGN_DIR" \
  results/logs

echo "============================================================"
echo "C14y/C14z — A budgets 25..31, three seeds"
echo "============================================================"

# ============================================================
# 1. BUILD THE NESTED N=25..31 DATASETS
# ============================================================

python - <<'PY'
from pathlib import Path
import json
import pandas as pd

ROOT = Path(".")

ORDER_PATH = (
    ROOT
    / "results/learning/anchor_design/C12b"
    / "C12B_ANCHOR_ORDER.csv"
)

ANCHOR_DIR = (
    ROOT
    / "assets/anchors/C12d"
)

OUTDIR = (
    ROOT
    / "results/learning/global_pinn"
    / "C14yz_A25_31_campaign"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

order = pd.read_csv(
    ORDER_PATH,
    low_memory=False,
)

a32 = pd.read_csv(
    ANCHOR_DIR
    / "C12D_ANCHORS_A_N032.csv",
    low_memory=False,
)

e16 = pd.read_csv(
    ANCHOR_DIR
    / "C12D_EVAL_A_N016.csv",
    low_memory=False,
)

ordered = (
    order[
        order["branch"] == "A"
    ]["global_index"]
    .astype(int)
    .drop_duplicates()
    .tolist()
)

if len(ordered) < 32:
    raise RuntimeError(
        f"Only {len(ordered)} ordered A configurations."
    )

g32 = set(
    a32["global_index"]
    .astype(int)
)

if set(ordered[:32]) != g32:
    raise RuntimeError(
        "Frozen C12b first 32 anchors do not match "
        "C12d A32. Stop."
    )

lookup = (
    a32
    .assign(
        global_index=lambda d:
            d["global_index"].astype(int)
    )
    .set_index(
        "global_index",
        drop=False,
    )
)

full_support_size = (
    len(e16) + 16
)

if full_support_size != 3809:
    raise RuntimeError(
        f"Unexpected A support size: "
        f"{full_support_size}"
    )

manifest = []

previous_gids = set(
    ordered[:24]
)

for budget in range(
    25,
    32,
):

    selected = ordered[
        :budget
    ]

    missing = [
        gid
        for gid in selected
        if gid not in lookup.index
    ]

    if missing:
        raise RuntimeError(
            f"N={budget}: missing gids "
            f"from frozen A32: {missing}"
        )

    anchors = (
        lookup
        .loc[selected]
        .reset_index(drop=True)
    )

    selected_set = set(
        selected
    )

    evaluation = e16[
        ~e16[
            "global_index"
        ]
        .astype(int)
        .isin(
            selected_set
        )
    ].copy()

    expected_eval = (
        full_support_size
        - budget
    )

    if len(anchors) != budget:
        raise RuntimeError(
            f"N={budget}: "
            f"got {len(anchors)} anchors."
        )

    if len(evaluation) != expected_eval:
        raise RuntimeError(
            f"N={budget}: expected "
            f"{expected_eval} eval points, "
            f"got {len(evaluation)}."
        )

    anchor_gids = set(
        anchors[
            "global_index"
        ].astype(int)
    )

    eval_gids = set(
        evaluation[
            "global_index"
        ].astype(int)
    )

    if anchor_gids & eval_gids:
        raise RuntimeError(
            f"N={budget}: anchor/eval leakage."
        )

    if not previous_gids.issubset(
        anchor_gids
    ):
        raise RuntimeError(
            f"N={budget}: nestedness failure."
        )

    if not anchor_gids.issubset(
        g32
    ):
        raise RuntimeError(
            f"N={budget}: not subset of A32."
        )

    anchor_path = (
        ANCHOR_DIR
        / f"C12D_ANCHORS_A_N{budget:03d}.csv"
    )

    eval_path = (
        ANCHOR_DIR
        / f"C12D_EVAL_A_N{budget:03d}.csv"
    )

    anchors.to_csv(
        anchor_path,
        index=False,
    )

    evaluation.to_csv(
        eval_path,
        index=False,
    )

    added_gid = ordered[
        budget - 1
    ]

    added = anchors[
        anchors["global_index"]
        .astype(int)
        == added_gid
    ].iloc[0]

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
                float(
                    added["Mach"]
                ),

            "new_alpha":
                float(
                    added["alpha"]
                ),

            "nested":
                True,

            "anchor_eval_leakage":
                False,
        }
    )

    previous_gids = (
        anchor_gids
    )

manifest_df = pd.DataFrame(
    manifest
)

manifest_df.to_csv(
    OUTDIR
    / "C14YZ_DATASET_MANIFEST.csv",
    index=False,
)

status = {
    "stage":
        "C14yz_A25_31_dataset_construction",

    "status":
        "PASS",

    "branch":
        "A",

    "budgets":
        list(
            range(
                25,
                32,
            )
        ),

    "full_support_size":
        full_support_size,

    "source_order":
        str(
            ORDER_PATH
        ),

    "nested":
        True,

    "anchor_eval_leakage":
        False,
}

(
    OUTDIR
    / "C14YZ_DATASET_STATUS.json"
).write_text(
    json.dumps(
        status,
        indent=2,
    )
    + "\n"
)

print()
print(
    manifest_df.to_string(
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
    echo "ERROR: dataset construction failed."
    exit 1
fi


# ============================================================
# 2. ENABLE BUDGETS 25..31 IN TRAINER
# ============================================================

python - <<'PY'
from pathlib import Path
import re

p = Path(
    "code/scripts/learning/"
    "c14h_train_A_corefactor.py"
)

s = p.read_text()

pattern = re.compile(
    r'('
    r'parser\.add_argument\(\s*'
    r'"--budget",.*?'
    r'choices=\[\s*'
    r')'
    r'(.*?)'
    r'('
    r'\],\s*'
    r'required=True,'
    r')',
    re.S,
)

m = pattern.search(s)

if not m:
    raise RuntimeError(
        "Could not locate --budget choices."
    )

existing = [
    int(x)
    for x in re.findall(
        r'\b\d+\b',
        m.group(2),
    )
]

budgets = sorted(
    set(
        existing
        + list(
            range(
                25,
                32,
            )
        )
    )
)

body = "\n".join(
    f"            {n},"
    for n in budgets
)

replacement = (
    m.group(1)
    + "\n"
    + body
    + "\n        "
    + m.group(3)
)

s = (
    s[:m.start()]
    + replacement
    + s[m.end():]
)

p.write_text(s)

print(
    "Enabled budgets:",
    budgets,
)
PY

if [ $? -ne 0 ]; then
    echo "ERROR: trainer budget patch failed."
    exit 1
fi


# ============================================================
# 3. COMPILE EVERYTHING BEFORE SUBMISSION
# ============================================================

PYTHONPATH="$WORK/Part_III:${PYTHONPATH:-}" \
python -m py_compile \
  code/scripts/learning/c14h_train_A_corefactor.py \
  code/scripts/learning/c14i_audit_A_corefactor.py

if [ $? -ne 0 ]; then
    echo "ERROR: Python compilation failed."
    exit 1
fi

echo
echo "Python compile: PASS"


# ============================================================
# 4. TRAIN ARRAY — 7 budgets x 3 seeds = 21 tasks
# ============================================================

cat > code/scripts/hpc/C14y_A25_31_train.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C14Y_ATRAIN
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-20
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C14Y_ATRAIN_%A_%a.out
#SBATCH --error=results/logs/C14Y_ATRAIN_%A_%a.err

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
    25
    26
    27
    28
    29
    30
    31
)

SEEDS=(
    12345
    23456
    34567
)

TASK_ID="$SLURM_ARRAY_TASK_ID"

BUDGET_INDEX=$(( TASK_ID / 3 ))
SEED_INDEX=$(( TASK_ID % 3 ))

BUDGET="${
    BUDGETS[
        $BUDGET_INDEX
    ]
}"

SEED="${
    SEEDS[
        $SEED_INDEX
    ]
}"

echo "============================================================"
echo "C14y TRAIN"
echo "task   = $TASK_ID"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
  code/scripts/learning/c14h_train_A_corefactor.py \
  --branch A \
  --budget "$BUDGET" \
  --steps 10000 \
  --seed "$SEED" \
  --core-scale 1.0
SLURM


# ============================================================
# 5. MODAL ARRAY — EXACT SAME TASK MAPPING
#    aftercorr => task i waits only for train task i
# ============================================================

cat > code/scripts/hpc/C14z_A25_31_modal.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C14Z_AMODAL
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-20
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C14Z_AMODAL_%A_%a.out
#SBATCH --error=results/logs/C14Z_AMODAL_%A_%a.err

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
    25
    26
    27
    28
    29
    30
    31
)

SEEDS=(
    12345
    23456
    34567
)

TASK_ID="$SLURM_ARRAY_TASK_ID"

BUDGET_INDEX=$(( TASK_ID / 3 ))
SEED_INDEX=$(( TASK_ID % 3 ))

BUDGET="${
    BUDGETS[
        $BUDGET_INDEX
    ]
}"

SEED="${
    SEEDS[
        $SEED_INDEX
    ]
}"

echo "============================================================"
echo "C14z FULL MODAL AUDIT"
echo "task   = $TASK_ID"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
  code/scripts/learning/c14i_audit_A_corefactor.py \
  --branch A \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --steps 10000 \
  --core-scale 1.0
SLURM


chmod +x \
  code/scripts/hpc/C14y_A25_31_train.slurm \
  code/scripts/hpc/C14z_A25_31_modal.slurm

bash -n \
  code/scripts/hpc/C14y_A25_31_train.slurm

if [ $? -ne 0 ]; then
    echo "ERROR: C14y Slurm syntax."
    exit 1
fi

bash -n \
  code/scripts/hpc/C14z_A25_31_modal.slurm

if [ $? -ne 0 ]; then
    echo "ERROR: C14z Slurm syntax."
    exit 1
fi


# ============================================================
# 6. SUBMIT TRAIN ARRAY
# ============================================================

TRAIN_SUBMIT=$(
    sbatch \
      code/scripts/hpc/C14y_A25_31_train.slurm
)

if [ $? -ne 0 ]; then
    echo "ERROR: training array submission failed."
    echo "$TRAIN_SUBMIT"
    exit 1
fi

TRAIN_JOBID=$(
    echo "$TRAIN_SUBMIT" \
    | awk '{print $4}'
)

if [ -z "$TRAIN_JOBID" ]; then
    echo "ERROR: could not parse training JOBID."
    exit 1
fi

echo
echo "TRAIN JOBID = $TRAIN_JOBID"


# ============================================================
# 7. SUBMIT CORRESPONDING MODAL ARRAY
# ============================================================

MODAL_SUBMIT=$(
    sbatch \
      --dependency="aftercorr:${TRAIN_JOBID}" \
      code/scripts/hpc/C14z_A25_31_modal.slurm
)

MODAL_RC=$?

if [ "$MODAL_RC" -ne 0 ]; then

    echo
    echo "aftercorr submission failed."
    echo "Falling back to afterok on full array."

    MODAL_SUBMIT=$(
        sbatch \
          --dependency="afterok:${TRAIN_JOBID}" \
          code/scripts/hpc/C14z_A25_31_modal.slurm
    )

    if [ $? -ne 0 ]; then
        echo "ERROR: modal submission failed."
        echo "$MODAL_SUBMIT"
        exit 1
    fi
fi

MODAL_JOBID=$(
    echo "$MODAL_SUBMIT" \
    | awk '{print $4}'
)

if [ -z "$MODAL_JOBID" ]; then
    echo "ERROR: could not parse modal JOBID."
    exit 1
fi

echo "MODAL JOBID = $MODAL_JOBID"


# ============================================================
# 8. SAVE IDS FOR LATER SHELL SESSIONS
# ============================================================

cat > \
  "$CAMPAIGN_DIR/job_ids.env" <<EOF
export C14Y_JOBID="$TRAIN_JOBID"
export C14Z_JOBID="$MODAL_JOBID"
EOF

cat > \
  "$CAMPAIGN_DIR/submission.txt" <<EOF
TRAIN_JOBID=$TRAIN_JOBID
MODAL_JOBID=$MODAL_JOBID
TRAIN_TASKS=21
MODAL_TASKS=21
BUDGETS=25,26,27,28,29,30,31
SEEDS=12345,23456,34567
EOF

echo
echo "============================================================"
echo "CAMPAIGN SUBMITTED"
echo "============================================================"
echo "train = $TRAIN_JOBID"
echo "modal = $MODAL_JOBID"
echo
echo "Job IDs saved to:"
echo "$CAMPAIGN_DIR/job_ids.env"
echo
echo "Current queue:"
squeue \
  -j "$TRAIN_JOBID,$MODAL_JOBID" \
  -o "%.18i %.14j %.2t %.10M %.6D %R"
