#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(".")

C19 = (
    ROOT
    / "results/learning/global_pinn"
    / "C19_spectral_diagnostics"
)

OUT = (
    ROOT
    / "results/learning/global_pinn"
    / "C20B_targeted_anchor_audit"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


CONSENSUS_PATH = (
    C19
    / "C19_FINAL_CROSSSEED_CONSENSUS.csv"
)

ANCHOR_CATALOG_PATH = (
    C19
    / "C19_FINAL_ANCHOR_CATALOG.csv"
)


# ============================================================
# C20B TARGET REGION
# ============================================================

M_MIN = 0.25
M_MAX = 0.55

ALPHA_MIN = 0.90

BASE_BUDGET = 20

N_SELECT = 12

SEVERITY_WEIGHT = 0.70
GEOMETRY_WEIGHT = 0.30


# ============================================================
# LOAD
# ============================================================

if not CONSENSUS_PATH.exists():
    raise FileNotFoundError(
        CONSENSUS_PATH
    )

if not ANCHOR_CATALOG_PATH.exists():
    raise FileNotFoundError(
        ANCHOR_CATALOG_PATH
    )


consensus = pd.read_csv(
    CONSENSUS_PATH,
    low_memory=False,
)

catalog = pd.read_csv(
    ANCHOR_CATALOG_PATH,
    low_memory=False,
)


b = (
    consensus[
        (
            consensus["branch"] == "B"
        )
        &
        (
            consensus["budget"]
            == BASE_BUDGET
        )
    ]
    .copy()
)


anchors = (
    catalog[
        (
            catalog["branch"] == "B"
        )
        &
        (
            catalog["budget"]
            == BASE_BUDGET
        )
    ]
    .copy()
)


if len(anchors) != BASE_BUDGET:
    raise RuntimeError(
        f"Expected {BASE_BUDGET} B anchors, "
        f"found {len(anchors)}"
    )


# ============================================================
# TARGET MASK
# ============================================================

target_mask = (
    b["Mach"].between(
        M_MIN,
        M_MAX,
    )
    &
    (
        b["alpha"]
        >= ALPHA_MIN
    )
)


target = (
    b[
        target_mask
    ]
    .copy()
)


if len(target) == 0:
    raise RuntimeError(
        "No points in C20B target region."
    )


existing_target = (
    target[
        target["is_anchor"]
    ]
)


# Only candidate points not already supervised.
candidates = (
    target[
        ~target["is_anchor"]
    ]
    .copy()
)


# Strongest possible robustness filter:
# bad on every one of the 3 seeds.
robust = (
    candidates[
        candidates[
            "n_seeds_ge_5pct"
        ]
        == 3
    ]
    .copy()
)


if len(robust) < N_SELECT:
    raise RuntimeError(
        f"Only {len(robust)} robust candidates; "
        f"need at least {N_SELECT}."
    )


# ============================================================
# NORMALIZED DOMAIN COORDINATES
#
# Distances are normalized using the entire B support,
# NOT only the small target region.
# ============================================================

M_SUPPORT_MIN = float(
    b["Mach"].min()
)

M_SUPPORT_MAX = float(
    b["Mach"].max()
)

A_SUPPORT_MIN = float(
    b["alpha"].min()
)

A_SUPPORT_MAX = float(
    b["alpha"].max()
)


M_SCALE = (
    M_SUPPORT_MAX
    - M_SUPPORT_MIN
)

A_SCALE = (
    A_SUPPORT_MAX
    - A_SUPPORT_MIN
)


def coordinates(df):

    return np.column_stack(
        [
            (
                df["Mach"].to_numpy(
                    dtype=float
                )
                - M_SUPPORT_MIN
            )
            / M_SCALE,

            (
                df["alpha"].to_numpy(
                    dtype=float
                )
                - A_SUPPORT_MIN
            )
            / A_SCALE,
        ]
    )


anchor_xy = coordinates(
    anchors
)

candidate_xy = coordinates(
    robust
)


# ============================================================
# ERROR SEVERITY
#
# Main problem identified in C19:
# systematic c_r bias.
#
# Use both mean-3-seed and worst-3-seed absolute c_r errors.
# ============================================================

def minmax(x):

    x = np.asarray(
        x,
        dtype=float,
    )

    lo = float(
        np.min(x)
    )

    hi = float(
        np.max(x)
    )

    if (
        hi
        - lo
        < 1.0e-15
    ):
        return np.ones_like(
            x
        )

    return (
        x
        - lo
    ) / (
        hi
        - lo
    )


mean_cr_score = minmax(
    robust[
        "cr_abs_mean3"
    ]
)

max_cr_score = minmax(
    robust[
        "cr_abs_max3"
    ]
)


# Primarily systematic error,
# secondarily worst-seed severity.
severity = (
    0.70
    * mean_cr_score
    +
    0.30
    * max_cr_score
)


robust[
    "severity_score"
] = severity


# ============================================================
# BASELINE DISTANCE TO EXISTING B20 ANCHORS
# ============================================================

dist_existing = np.sqrt(
    (
        (
            candidate_xy[
                :,
                None,
                :
            ]
            -
            anchor_xy[
                None,
                :,
                :
            ]
        )
        ** 2
    )
    .sum(
        axis=2
    )
)


robust[
    "distance_to_existing_anchor"
] = (
    dist_existing.min(
        axis=1
    )
)


# ============================================================
# PURE ERROR RANK
# ============================================================

robust[
    "severity_rank"
] = (
    robust[
        "severity_score"
    ]
    .rank(
        method="first",
        ascending=False,
    )
    .astype(int)
)


# ============================================================
# GREEDY TARGETED SELECTION
#
# score =
#   70% spectral severity
#   30% geometric novelty
#
# After every selected point, distance is recomputed against
# existing B20 + already selected targeted anchors.
#
# Therefore:
#   first 4  -> +4
#   first 8  -> +8
#   first 12 -> +12
#
# are automatically nested.
# ============================================================

robust = (
    robust
    .reset_index(
        drop=True
    )
)


candidate_xy = coordinates(
    robust
)


selected = []

selection_records = []


for step in range(
    1,
    N_SELECT + 1,
):

    available = [
        i
        for i
        in range(
            len(robust)
        )
        if i not in selected
    ]


    if selected:

        selected_xy = (
            candidate_xy[
                selected
            ]
        )

        supervised_xy = np.vstack(
            [
                anchor_xy,
                selected_xy,
            ]
        )

    else:

        supervised_xy = (
            anchor_xy
        )


    avail_xy = (
        candidate_xy[
            available
        ]
    )


    dmat = np.sqrt(
        (
            (
                avail_xy[
                    :,
                    None,
                    :
                ]
                -
                supervised_xy[
                    None,
                    :,
                    :
                ]
            )
            ** 2
        )
        .sum(
            axis=2
        )
    )


    min_distance = (
        dmat.min(
            axis=1
        )
    )


    geometry_score = minmax(
        min_distance
    )


    severity_score = (
        robust.loc[
            available,
            "severity_score",
        ]
        .to_numpy(
            dtype=float
        )
    )


    combined_score = (
        SEVERITY_WEIGHT
        * severity_score
        +
        GEOMETRY_WEIGHT
        * geometry_score
    )


    best_local = int(
        np.argmax(
            combined_score
        )
    )

    best_index = (
        available[
            best_local
        ]
    )


    selected.append(
        best_index
    )


    row = (
        robust.iloc[
            best_index
        ]
    )


    selection_records.append(
        {
            "selection_rank":
                step,

            "global_index":
                int(
                    row[
                        "global_index"
                    ]
                ),

            "Mach":
                float(
                    row[
                        "Mach"
                    ]
                ),

            "alpha":
                float(
                    row[
                        "alpha"
                    ]
                ),

            "cr_ref":
                float(
                    row[
                        "cr_ref"
                    ]
                ),

            "ci_ref":
                float(
                    row[
                        "ci_ref"
                    ]
                ),

            "c_rel_mean3":
                float(
                    row[
                        "c_rel_mean3"
                    ]
                ),

            "c_rel_max3":
                float(
                    row[
                        "c_rel_max3"
                    ]
                ),

            "dc_abs_mean3":
                float(
                    row[
                        "dc_abs_mean3"
                    ]
                ),

            "cr_abs_mean3":
                float(
                    row[
                        "cr_abs_mean3"
                    ]
                ),

            "cr_abs_max3":
                float(
                    row[
                        "cr_abs_max3"
                    ]
                ),

            "ci_abs_mean3":
                float(
                    row[
                        "ci_abs_mean3"
                    ]
                ),

            "p_rel_l2_mean3":
                float(
                    row[
                        "p_rel_l2_mean3"
                    ]
                ),

            "overlap_min3":
                float(
                    row[
                        "overlap_min3"
                    ]
                ),

            "distance_before_selection":
                float(
                    min_distance[
                        best_local
                    ]
                ),

            "severity_score":
                float(
                    severity_score[
                        best_local
                    ]
                ),

            "geometry_score":
                float(
                    geometry_score[
                        best_local
                    ]
                ),

            "combined_score":
                float(
                    combined_score[
                        best_local
                    ]
                ),
        }
    )


selection = pd.DataFrame(
    selection_records
)


# ============================================================
# LABEL ALL CANDIDATES
# ============================================================

rank_map = {
    int(row["global_index"]):
        int(row["selection_rank"])

    for _, row
    in selection.iterrows()
}


robust[
    "selection_rank"
] = (
    robust[
        "global_index"
    ]
    .map(
        rank_map
    )
)


robust[
    "selected_add4"
] = (
    robust[
        "selection_rank"
    ]
    .between(
        1,
        4,
    )
)


robust[
    "selected_add8"
] = (
    robust[
        "selection_rank"
    ]
    .between(
        1,
        8,
    )
)


robust[
    "selected_add12"
] = (
    robust[
        "selection_rank"
    ]
    .between(
        1,
        12,
    )
)


# ============================================================
# COVERAGE IMPROVEMENT
# ============================================================

target_xy = coordinates(
    target
)


def coverage_stats(
    extra_df,
):

    if len(extra_df):

        extra_xy = coordinates(
            extra_df
        )

        supervised = np.vstack(
            [
                anchor_xy,
                extra_xy,
            ]
        )

    else:

        supervised = anchor_xy


    d = np.sqrt(
        (
            (
                target_xy[
                    :,
                    None,
                    :
                ]
                -
                supervised[
                    None,
                    :,
                    :
                ]
            )
            ** 2
        )
        .sum(
            axis=2
        )
    )


    nearest = (
        d.min(
            axis=1
        )
    )


    return {
        "mean_nearest_distance":
            float(
                np.mean(
                    nearest
                )
            ),

        "p95_nearest_distance":
            float(
                np.quantile(
                    nearest,
                    0.95,
                )
            ),

        "max_nearest_distance":
            float(
                np.max(
                    nearest
                )
            ),
    }


coverage_rows = []


for label, n in [
    ("B20", 0),
    ("B20+4", 4),
    ("B20+8", 8),
    ("B20+12", 12),
]:

    if n == 0:

        extra = (
            selection.iloc[
                0:0
            ]
        )

    else:

        gids = set(
            selection
            .head(n)[
                "global_index"
            ]
            .astype(int)
        )

        extra = (
            target[
                target[
                    "global_index"
                ]
                .isin(
                    gids
                )
            ]
        )


    stats = coverage_stats(
        extra
    )


    coverage_rows.append(
        {
            "design":
                label,

            "n_total_anchors":
                BASE_BUDGET
                + n,

            "n_targeted_added":
                n,

            **stats,
        }
    )


coverage = pd.DataFrame(
    coverage_rows
)


# ============================================================
# ERROR LANDSCAPE BY MACH
# ============================================================

mach_rows = []


for mach, g in target.groupby(
    "Mach",
    sort=True,
):

    worst_i = (
        g[
            "cr_abs_mean3"
        ]
        .idxmax()
    )

    worst = (
        g.loc[
            worst_i
        ]
    )


    mach_rows.append(
        {
            "Mach":
                float(
                    mach
                ),

            "n_points":
                int(
                    len(g)
                ),

            "alpha_min":
                float(
                    g[
                        "alpha"
                    ].min()
                ),

            "alpha_max":
                float(
                    g[
                        "alpha"
                    ].max()
                ),

            "mean_cr_abs_error":
                float(
                    g[
                        "cr_abs_mean3"
                    ].mean()
                ),

            "max_cr_abs_error":
                float(
                    g[
                        "cr_abs_mean3"
                    ].max()
                ),

            "worst_alpha":
                float(
                    worst[
                        "alpha"
                    ]
                ),

            "worst_global_index":
                int(
                    worst[
                        "global_index"
                    ]
                ),

            "worst_c_rel_mean3":
                float(
                    worst[
                        "c_rel_mean3"
                    ]
                ),
        }
    )


by_mach = pd.DataFrame(
    mach_rows
)


# ============================================================
# SAVE
# ============================================================

candidate_cols = [
    "global_index",
    "Mach",
    "alpha",
    "cr_ref",
    "ci_ref",
    "c_rel_mean3",
    "c_rel_max3",
    "dc_abs_mean3",
    "dc_abs_max3",
    "cr_abs_mean3",
    "cr_abs_max3",
    "ci_abs_mean3",
    "ci_abs_max3",
    "p_rel_l2_mean3",
    "overlap_min3",
    "n_seeds_ge_5pct",
    "nearest_anchor_distance_norm",
    "nearest_anchor_gid",
    "severity_score",
    "severity_rank",
    "selection_rank",
    "selected_add4",
    "selected_add8",
    "selected_add12",
]


robust[
    candidate_cols
].sort_values(
    [
        "severity_rank",
        "global_index",
    ]
).to_csv(
    OUT
    / "C20B_ALL_TARGET_CANDIDATES.csv",
    index=False,
)


selection.to_csv(
    OUT
    / "C20B_PROPOSED_NEW_ANCHORS_12.csv",
    index=False,
)


selection.head(
    4
).to_csv(
    OUT
    / "C20B_PROPOSED_ADD4.csv",
    index=False,
)


selection.head(
    8
).to_csv(
    OUT
    / "C20B_PROPOSED_ADD8.csv",
    index=False,
)


selection.head(
    12
).to_csv(
    OUT
    / "C20B_PROPOSED_ADD12.csv",
    index=False,
)


coverage.to_csv(
    OUT
    / "C20B_COVERAGE_IMPROVEMENT.csv",
    index=False,
)


by_mach.to_csv(
    OUT
    / "C20B_ERROR_BY_MACH.csv",
    index=False,
)


# ============================================================
# REPORT
# ============================================================

pd.set_option(
    "display.max_columns",
    None,
)

pd.set_option(
    "display.width",
    240,
)


print()
print("=" * 180)
print(
    "C20B — TARGETED ANCHOR PRESELECTION AUDIT"
)
print("=" * 180)

print(
    f"B20 anchors total              : "
    f"{len(anchors)}"
)

print(
    f"Target-region C11 points       : "
    f"{len(target)}"
)

print(
    f"Existing anchors in region     : "
    f"{len(existing_target)}"
)

print(
    f"Non-anchor candidates          : "
    f"{len(candidates)}"
)

print(
    f"Bad on 3/3 seeds (>=5%)        : "
    f"{len(robust)}"
)


print()
print("=" * 180)
print(
    "ERROR LANDSCAPE BY MACH"
)
print("=" * 180)

print(
    by_mach.to_string(
        index=False
    )
)


print()
print("=" * 180)
print(
    "TOP 20 PURE SPECTRAL-ERROR CANDIDATES"
)
print("=" * 180)

print(
    robust
    .sort_values(
        "severity_score",
        ascending=False,
    )
    .head(20)
    [
        [
            "global_index",
            "Mach",
            "alpha",
            "cr_ref",
            "ci_ref",
            "cr_abs_mean3",
            "cr_abs_max3",
            "c_rel_mean3",
            "c_rel_max3",
            "p_rel_l2_mean3",
            "overlap_min3",
            "nearest_anchor_distance_norm",
        ]
    ]
    .to_string(
        index=False
    )
)


print()
print("=" * 180)
print(
    "PROPOSED NESTED TARGETED ANCHORS"
)
print("=" * 180)

print(
    selection.to_string(
        index=False
    )
)


print()
print("=" * 180)
print(
    "TARGET-REGION GEOMETRIC COVERAGE"
)
print("=" * 180)

print(
    coverage.to_string(
        index=False
    )
)


print()
print("=" * 180)
print(
    "NESTED SETS"
)
print("=" * 180)

for n in [
    4,
    8,
    12,
]:

    print()
    print(
        f"B20 + {n}"
    )

    print(
        selection
        .head(n)
        [
            [
                "selection_rank",
                "global_index",
                "Mach",
                "alpha",
                "cr_ref",
                "ci_ref",
                "cr_abs_mean3",
                "c_rel_mean3",
            ]
        ]
        .to_string(
            index=False
        )
    )


status = {
    "status":
        "PASS",

    "base_budget":
        BASE_BUDGET,

    "target_region": {
        "Mach_min":
            M_MIN,

        "Mach_max":
            M_MAX,

        "alpha_min":
            ALPHA_MIN,
    },

    "existing_anchors_in_target_region":
        int(
            len(
                existing_target
            )
        ),

    "candidate_points":
        int(
            len(
                candidates
            )
        ),

    "robust_bad_3of3_candidates":
        int(
            len(
                robust
            )
        ),

    "selection":
        selection[
            [
                "selection_rank",
                "global_index",
                "Mach",
                "alpha",
            ]
        ].to_dict(
            orient="records"
        ),
}


(
    OUT
    / "C20B_AUDIT_STATUS.json"
).write_text(
    json.dumps(
        status,
        indent=2,
    )
    + "\n"
)


print()
print("=" * 180)
print(
    "SAVED"
)
print("=" * 180)

for name in [
    "C20B_ALL_TARGET_CANDIDATES.csv",
    "C20B_PROPOSED_NEW_ANCHORS_12.csv",
    "C20B_PROPOSED_ADD4.csv",
    "C20B_PROPOSED_ADD8.csv",
    "C20B_PROPOSED_ADD12.csv",
    "C20B_COVERAGE_IMPROVEMENT.csv",
    "C20B_ERROR_BY_MACH.csv",
    "C20B_AUDIT_STATUS.json",
]:

    print(
        OUT
        / name
    )
