#!/usr/bin/env python3

from pathlib import Path
import json
import math
import re

import pandas as pd


ROOT = Path(".")
CAMPAIGN = (
    ROOT
    / "results/learning/global_pinn"
    / "C15_B08_15_campaign"
)

LOGDIR = (
    ROOT
    / "results/logs"
)

JOB_ENV = (
    CAMPAIGN
    / "C15_FINAL_job_ids.env"
)

RULE_PATH = (
    CAMPAIGN
    / "C15_B_MINIMAL_BUDGET_RULE.json"
)

REF_PATH = (
    CAMPAIGN
    / "C15_B16_REFERENCE_SUMMARIES.csv"
)

SEEDS = [
    12345,
    23456,
    34567,
]

BUDGETS = list(
    range(8, 16)
)


# ============================================================
# 1. Recover actual successful array ID
# ============================================================

text = JOB_ENV.read_text()

m = re.search(
    r'C15_FINAL_JOBID="([^"]+)"',
    text,
)

if not m:
    raise RuntimeError(
        f"Cannot recover job ID from {JOB_ENV}"
    )

JOBID = m.group(1)

print(
    f"ARRAY JOBID = {JOBID}"
)


# ============================================================
# 2. Parse GLOBAL table directly from each successful .out
# ============================================================

def parse_global_table(path):

    lines = path.read_text(
        errors="replace"
    ).splitlines()

    global_pos = None

    for i, line in enumerate(lines):
        if line.strip() == "GLOBAL":
            global_pos = i
            break

    if global_pos is None:
        raise RuntimeError(
            f"{path}: GLOBAL section not found"
        )

    header = None
    values = None

    for line in lines[
        global_pos + 1:
    ]:

        s = line.strip()

        if not s:
            continue

        if set(s) == {"="}:
            continue

        if (
            header is None
            and s.startswith(
                "branch "
            )
        ):
            header = s.split()
            continue

        if header is not None:
            values = s.split()
            break

    if header is None:
        raise RuntimeError(
            f"{path}: GLOBAL header not found"
        )

    if values is None:
        raise RuntimeError(
            f"{path}: GLOBAL values not found"
        )

    if len(header) != len(values):
        raise RuntimeError(
            f"{path}: header/value mismatch "
            f"{len(header)} != {len(values)}\n"
            f"HEADER={header}\n"
            f"VALUES={values}"
        )

    return dict(
        zip(
            header,
            values,
        )
    )


rows = []

for task in range(24):

    budget = (
        BUDGETS[
            task // 3
        ]
    )

    seed = (
        SEEDS[
            task % 3
        ]
    )

    p = (
        LOGDIR
        / (
            f"C15_FINAL_B_"
            f"{JOBID}_{task}.out"
        )
    )

    if not p.exists():
        raise FileNotFoundError(p)

    x = parse_global_table(p)

    if x["branch"] != "B":
        raise RuntimeError(
            f"{p}: branch={x['branch']}"
        )

    if int(x["budget"]) != budget:
        raise RuntimeError(
            f"{p}: expected budget={budget}, "
            f"got {x['budget']}"
        )

    if int(x["seed"]) != seed:
        raise RuntimeError(
            f"{p}: expected seed={seed}, "
            f"got {x['seed']}"
        )

    rows.append(
        {
            "branch": "B",
            "budget": budget,
            "seed": seed,
            "n_eval":
                int(x["n_eval"]),

            "cr_mae":
                float(x["cr_mae"]),

            "cr_max_abs":
                float(x["cr_max_abs"]),

            "ci_mae":
                float(x["ci_mae"]),

            "ci_max_abs":
                float(x["ci_max_abs"]),

            "n_ci_negative":
                int(x["n_ci_negative"]),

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

            "overlap_mean":
                float(
                    x["overlap_mean"]
                ),

            "overlap_p05":
                float(
                    x["overlap_p05"]
                ),

            "overlap_min":
                float(
                    x["overlap_min"]
                ),

            "source_log":
                str(p),
        }
    )


df = pd.DataFrame(rows)


# ============================================================
# 3. Add frozen B16 reference
# ============================================================

if not REF_PATH.exists():
    raise FileNotFoundError(
        f"Missing frozen B16 reference: {REF_PATH}"
    )

ref = pd.read_csv(
    REF_PATH
)

required_ref = {
    "seed",
    "cr_mae",
    "ci_mae",
    "p_rel_l2_mean",
    "p_rel_l2_p95",
    "p_rel_l2_max",
    "overlap_min",
}

missing = (
    required_ref
    - set(ref.columns)
)

if missing:
    raise RuntimeError(
        f"B16 reference missing columns: "
        f"{sorted(missing)}"
    )

ref_rows = []

for seed in SEEDS:

    q = ref[
        ref["seed"].astype(int)
        == seed
    ]

    if len(q) != 1:
        raise RuntimeError(
            f"B16 seed {seed}: "
            f"expected 1 row, got {len(q)}"
        )

    x = q.iloc[0]

    ref_rows.append(
        {
            "branch": "B",
            "budget": 16,
            "seed": seed,
            "n_eval": 5403 - 16,

            "cr_mae":
                float(x["cr_mae"]),

            "cr_max_abs":
                math.nan,

            "ci_mae":
                float(x["ci_mae"]),

            "ci_max_abs":
                math.nan,

            "n_ci_negative":
                math.nan,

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

            "overlap_mean":
                math.nan,

            "overlap_p05":
                math.nan,

            "overlap_min":
                float(
                    x["overlap_min"]
                ),

            "source_log":
                "frozen_B16_reference",
        }
    )

df = pd.concat(
    [
        df,
        pd.DataFrame(
            ref_rows
        ),
    ],
    ignore_index=True,
)


# ============================================================
# 4. Load criterion frozen BEFORE B8..B15 evaluation
# ============================================================

rule = json.loads(
    RULE_PATH.read_text()
)

limits = rule["limits"]

CR_MAX = float(
    limits["cr_mae_max"]
)

CI_MAX = float(
    limits["ci_mae_max"]
)

PMEAN_MAX = float(
    limits["p_rel_l2_mean_max"]
)

P95_MAX = float(
    limits["p_rel_l2_p95_max"]
)

PMAX_MAX = float(
    limits["p_rel_l2_max_max"]
)

OVERLAP_MIN = float(
    limits["overlap_min"]
)


print()
print(
    "==============================================="
)
print(
    "FROZEN B ACCEPTANCE LIMITS"
)
print(
    "==============================================="
)

print(
    f"cr_mae          <= {CR_MAX:.9f}"
)
print(
    f"ci_mae          <= {CI_MAX:.9f}"
)
print(
    f"p_rel_l2_mean   <= {PMEAN_MAX:.9f}"
)
print(
    f"p_rel_l2_p95    <= {P95_MAX:.9f}"
)
print(
    f"p_rel_l2_max    <= {PMAX_MAX:.9f}"
)
print(
    f"overlap_min     >= {OVERLAP_MIN:.9f}"
)
print(
    "n_ci_negative   = diagnostic only"
)


# ============================================================
# 5. Per-seed verdict
# ============================================================

df["pass_cr"] = (
    df["cr_mae"]
    <= CR_MAX
)

df["pass_ci"] = (
    df["ci_mae"]
    <= CI_MAX
)

df["pass_pmean"] = (
    df["p_rel_l2_mean"]
    <= PMEAN_MAX
)

df["pass_p95"] = (
    df["p_rel_l2_p95"]
    <= P95_MAX
)

df["pass_pmax"] = (
    df["p_rel_l2_max"]
    <= PMAX_MAX
)

df["pass_overlap"] = (
    df["overlap_min"]
    >= OVERLAP_MIN
)

gate_cols = [
    "pass_cr",
    "pass_ci",
    "pass_pmean",
    "pass_p95",
    "pass_pmax",
    "pass_overlap",
]

df["pass_seed"] = (
    df[gate_cols]
    .all(axis=1)
)


def failure_reason(row):

    failures = []

    mapping = [
        (
            "pass_cr",
            "cr_mae",
        ),
        (
            "pass_ci",
            "ci_mae",
        ),
        (
            "pass_pmean",
            "p_mean",
        ),
        (
            "pass_p95",
            "p95",
        ),
        (
            "pass_pmax",
            "pmax",
        ),
        (
            "pass_overlap",
            "overlap",
        ),
    ]

    for col, name in mapping:
        if not bool(row[col]):
            failures.append(name)

    return (
        "PASS"
        if not failures
        else ",".join(failures)
    )


df["verdict"] = df.apply(
    failure_reason,
    axis=1,
)


# ============================================================
# 6. Robust verdict per budget
# ============================================================

budget_rows = []

for budget, g in df.groupby(
    "budget",
    sort=True,
):

    if len(g) != 3:
        raise RuntimeError(
            f"N={budget}: expected 3 seeds, "
            f"got {len(g)}"
        )

    budget_rows.append(
        {
            "budget":
                int(budget),

            "n_seed_pass":
                int(
                    g["pass_seed"].sum()
                ),

            "robust_pass":
                bool(
                    g["pass_seed"].all()
                ),

            "worst_cr_mae":
                float(
                    g["cr_mae"].max()
                ),

            "worst_ci_mae":
                float(
                    g["ci_mae"].max()
                ),

            "worst_p_mean":
                float(
                    g[
                        "p_rel_l2_mean"
                    ].max()
                ),

            "worst_p95":
                float(
                    g[
                        "p_rel_l2_p95"
                    ].max()
                ),

            "worst_pmax":
                float(
                    g[
                        "p_rel_l2_max"
                    ].max()
                ),

            "worst_overlap_min":
                float(
                    g[
                        "overlap_min"
                    ].min()
                ),

            "max_n_ci_negative":
                (
                    int(
                        g[
                            "n_ci_negative"
                        ]
                        .dropna()
                        .max()
                    )
                    if g[
                        "n_ci_negative"
                    ].notna().any()
                    else None
                ),
        }
    )

budgets = pd.DataFrame(
    budget_rows
)

passing = budgets[
    budgets["robust_pass"]
]

if len(passing) == 0:
    raise RuntimeError(
        "No robust budget found in N=8..16."
    )

NB = int(
    passing[
        "budget"
    ].min()
)


# ============================================================
# 7. Save everything
# ============================================================

df = df.sort_values(
    [
        "budget",
        "seed",
    ]
).reset_index(
    drop=True
)

budgets = budgets.sort_values(
    "budget"
).reset_index(
    drop=True
)

df.to_csv(
    CAMPAIGN
    / "C15_FINAL_B_RUN_VERDICTS.csv",
    index=False,
)

budgets.to_csv(
    CAMPAIGN
    / "C15_FINAL_B_BUDGET_VERDICTS.csv",
    index=False,
)


final = {
    "stage":
        "C15_FINAL_BRANCH_B_ANCHOR_BUDGET",

    "status":
        "FROZEN",

    "branch":
        "B",

    "pressure_parity":
        "even_varicose",

    "search_range":
        [
            8,
            16,
        ],

    "seeds":
        SEEDS,

    "criterion_source":
        str(
            RULE_PATH
        ),

    "criterion":
        limits,

    "negative_ci_policy":
        (
            "diagnostic_only_not_acceptance_gate"
        ),

    "minimal_robust_anchor_budget":
        NB,

    "interpretation":
        (
            "Minimal robust B anchor budget "
            "within the frozen N=8..16 search "
            "range, architecture, support, "
            "nested anchor ordering, training "
            "protocol, three seeds, and frozen "
            "B acceptance criterion."
        ),
}

(
    CAMPAIGN
    / "C15_FINAL_B_ANCHOR_BUDGET.json"
).write_text(
    json.dumps(
        final,
        indent=2,
    )
    + "\n"
)


# ============================================================
# 8. Print useful tables
# ============================================================

print()
print(
    "==============================================="
)
print(
    "PER-SEED VERDICTS"
)
print(
    "==============================================="
)

cols = [
    "budget",
    "seed",
    "cr_mae",
    "ci_mae",
    "p_rel_l2_mean",
    "p_rel_l2_p95",
    "p_rel_l2_max",
    "overlap_min",
    "n_ci_negative",
    "verdict",
]

print(
    df[cols].to_string(
        index=False
    )
)


print()
print(
    "==============================================="
)
print(
    "ROBUST VERDICT PER BUDGET"
)
print(
    "==============================================="
)

print(
    budgets.to_string(
        index=False
    )
)


print()
print(
    "==============================================="
)
print(
    "FINAL B DECISION"
)
print(
    "==============================================="
)

print(
    f"N_B = {NB}"
)

print()
print(
    "Saved:"
)

print(
    CAMPAIGN
    / "C15_FINAL_B_RUN_VERDICTS.csv"
)

print(
    CAMPAIGN
    / "C15_FINAL_B_BUDGET_VERDICTS.csv"
)

print(
    CAMPAIGN
    / "C15_FINAL_B_ANCHOR_BUDGET.json"
)
