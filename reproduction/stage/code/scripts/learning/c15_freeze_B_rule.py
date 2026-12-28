from pathlib import Path
import json
import pandas as pd

ROOT = Path(
    "results/learning/global_pinn"
)

OUTDIR = (
    ROOT
    / "C15_B08_15_campaign"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

# ============================================================
# Validated historical B16 results
# C13g / C14 confirmation campaign.
#
# These values are frozen BEFORE evaluating any B8..B15 run.
# ============================================================

rows = [
    {
        "seed": 12345,
        "cr_mae": 0.031982,
        "ci_mae": 0.008386,
        "p_rel_l2_mean": 0.049128,
        "p_rel_l2_p95": 0.086937,
        "p_rel_l2_max": 0.141547,
        "overlap_min": 0.989954,
    },
    {
        "seed": 23456,
        "cr_mae": 0.031308,
        "ci_mae": 0.009120,
        "p_rel_l2_mean": 0.056257,
        "p_rel_l2_p95": 0.087849,
        "p_rel_l2_max": 0.110874,
        "overlap_min": 0.995919,
    },
    {
        "seed": 34567,
        "cr_mae": 0.038259,
        "ci_mae": 0.010576,
        "p_rel_l2_mean": 0.057250,
        "p_rel_l2_p95": 0.099263,
        "p_rel_l2_max": 0.122591,
        "overlap_min": 0.995303,
    },
]

df = pd.DataFrame(rows)

# Worst confirmed B16 value across the 3 seeds.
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

FACTOR = 2.0

limits = {
    "cr_mae_max":
        FACTOR
        * baseline["cr_mae"],

    "ci_mae_max":
        FACTOR
        * baseline["ci_mae"],

    "p_rel_l2_mean_max":
        FACTOR
        * baseline["p_rel_l2_mean"],

    "p_rel_l2_p95_max":
        FACTOR
        * baseline["p_rel_l2_p95"],

    "p_rel_l2_max_max":
        FACTOR
        * baseline["p_rel_l2_max"],

    # Use 1 - overlap as the error quantity.
    "overlap_min":
        1.0
        - FACTOR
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
        [
            12345,
            23456,
            34567,
        ],

    "reference_origin":
        (
            "Validated B16 C13g/C14 "
            "three-seed confirmation"
        ),

    "reference_three_seed_values":
        rows,

    "reference_three_seed_envelope":
        baseline,

    "factor":
        FACTOR,

    "limits":
        limits,

    "ci_negative_count":
        (
            "DIAGNOSTIC_ONLY; not an acceptance gate "
            "for branch B because the validated B16 "
            "reference itself contains near-neutral "
            "negative-ci predictions."
        ),

    "criterion":
        (
            "A budget is robust only if all three "
            "seeds satisfy all frozen continuous "
            "spectral/modal limits."
        ),
}

df.to_csv(
    OUTDIR
    / "C15_B16_REFERENCE_SUMMARIES.csv",
    index=False,
)

out = (
    OUTDIR
    / "C15_B_MINIMAL_BUDGET_RULE.json"
)

out.write_text(
    json.dumps(
        rule,
        indent=2,
    )
    + "\n"
)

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
    "========== THREE-SEED ENVELOPE =========="
)

for k, v in baseline.items():
    print(
        f"{k:24s} = {v:.10f}"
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
    "RULE FROZEN:",
    out,
)
