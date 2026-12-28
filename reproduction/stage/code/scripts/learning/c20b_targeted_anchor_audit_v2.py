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
    / "C20B_targeted_anchor_audit_v2"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


CONSENSUS = (
    C19
    / "C19_FINAL_CROSSSEED_CONSENSUS.csv"
)

ANCHORS = (
    C19
    / "C19_FINAL_ANCHOR_CATALOG.csv"
)


BASE_BUDGET = 20

M_MIN = 0.25
M_MAX = 0.55
ALPHA_MIN = 0.90

LOW_ALPHA_EDGE = 0.92


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(
    CONSENSUS,
    low_memory=False,
)

anchor_catalog = pd.read_csv(
    ANCHORS,
    low_memory=False,
)


b = (
    df[
        (df["branch"] == "B")
        &
        (df["budget"] == BASE_BUDGET)
    ]
    .copy()
)


existing = (
    anchor_catalog[
        (anchor_catalog["branch"] == "B")
        &
        (anchor_catalog["budget"] == BASE_BUDGET)
    ]
    .copy()
)


if len(existing) != BASE_BUDGET:
    raise RuntimeError(
        f"Expected {BASE_BUDGET} existing B anchors, "
        f"found {len(existing)}"
    )


target = (
    b[
        b["Mach"].between(
            M_MIN,
            M_MAX,
        )
        &
        (b["alpha"] >= ALPHA_MIN)
    ]
    .copy()
)


candidates = (
    target[
        (~target["is_anchor"])
        &
        (target["n_seeds_ge_5pct"] == 3)
    ]
    .copy()
    .reset_index(drop=True)
)


print(
    "Target points:",
    len(target),
)

print(
    "Robust 3/3 candidates:",
    len(candidates),
)


# ============================================================
# NORMALIZED COORDINATES USING FULL B DOMAIN
# ============================================================

M0 = float(
    b["Mach"].min()
)

M1 = float(
    b["Mach"].max()
)

A0 = float(
    b["alpha"].min()
)

A1 = float(
    b["alpha"].max()
)


def coords(x):

    return np.column_stack(
        [
            (
                x["Mach"].to_numpy(float)
                - M0
            )
            / (M1 - M0),

            (
                x["alpha"].to_numpy(float)
                - A0
            )
            / (A1 - A0),
        ]
    )


existing_xy = coords(
    existing
)


candidate_xy = coords(
    candidates
)


# ============================================================
# SPECTRAL SEVERITY
# ============================================================

def minmax(x):

    x = np.asarray(
        x,
        dtype=float,
    )

    lo = np.min(x)
    hi = np.max(x)

    if hi - lo < 1e-15:
        return np.ones_like(x)

    return (
        x - lo
    ) / (
        hi - lo
    )


severity = (
    0.70
    * minmax(
        candidates[
            "cr_abs_mean3"
        ]
    )
    +
    0.30
    * minmax(
        candidates[
            "cr_abs_max3"
        ]
    )
)


candidates[
    "severity_score"
] = severity


# ============================================================
# SELECTION HELPER
# ============================================================

selected = []


def select_one(
    allowed_mask,
    label,
    severity_weight=0.60,
):

    available = [
        i
        for i in range(len(candidates))
        if (
            i not in selected
            and bool(
                allowed_mask.iloc[i]
            )
        )
    ]

    if not available:

        print(
            "WARNING: no candidate for",
            label,
        )
        return None


    if selected:

        supervised = np.vstack(
            [
                existing_xy,
                candidate_xy[
                    selected
                ],
            ]
        )

    else:

        supervised = existing_xy


    xy = candidate_xy[
        available
    ]


    dist = np.sqrt(
        (
            (
                xy[:, None, :]
                -
                supervised[None, :, :]
            )
            ** 2
        ).sum(axis=2)
    )


    novelty = (
        dist.min(axis=1)
    )


    novelty_score = minmax(
        novelty
    )


    sev = (
        candidates.loc[
            available,
            "severity_score",
        ]
        .to_numpy(float)
    )


    combined = (
        severity_weight
        * sev
        +
        (
            1.0
            - severity_weight
        )
        * novelty_score
    )


    j = int(
        np.argmax(
            combined
        )
    )

    idx = available[j]

    selected.append(
        idx
    )


    return {
        "index":
            idx,

        "stage_label":
            label,

        "distance_before_selection":
            float(
                novelty[j]
            ),

        "severity_score":
            float(
                sev[j]
            ),

        "geometry_score":
            float(
                novelty_score[j]
            ),

        "combined_score":
            float(
                combined[j]
            ),
    }


records = []


def save_selection_record(
    result,
):

    if result is None:
        return

    row = candidates.iloc[
        result["index"]
    ]

    records.append(
        {
            "selection_rank":
                len(records) + 1,

            "stage_label":
                result[
                    "stage_label"
                ],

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
                result[
                    "distance_before_selection"
                ],

            "severity_score":
                result[
                    "severity_score"
                ],

            "geometry_score":
                result[
                    "geometry_score"
                ],

            "combined_score":
                result[
                    "combined_score"
                ],
        }
    )


# ============================================================
# STAGE 1 -> +4
#
# Explicit broad Mach coverage.
# ============================================================

stage1_bins = [
    (
        "S1_low_M",
        0.25,
        0.30,
    ),

    (
        "S1_midlow_M",
        0.35,
        0.40,
    ),

    (
        "S1_midhigh_M",
        0.45,
        0.45,
    ),

    (
        "S1_high_M",
        0.50,
        0.55,
    ),
]


for label, lo, hi in stage1_bins:

    mask = (
        candidates[
            "Mach"
        ]
        .between(
            lo - 1e-12,
            hi + 1e-12,
        )
    )

    result = select_one(
        mask,
        label,
        severity_weight=0.65,
    )

    save_selection_record(
        result
    )


if len(selected) != 4:
    raise RuntimeError(
        f"Stage 1 produced "
        f"{len(selected)} points, expected 4."
    )


# ============================================================
# STAGE 2 -> +8
#
# Guarantee every discrete Mach slice is represented.
# ============================================================

mach_levels = sorted(
    target[
        "Mach"
    ]
    .unique()
)


represented = {
    round(
        float(
            candidates.iloc[i][
                "Mach"
            ]
        ),
        8,
    )
    for i in selected
}


for mach in mach_levels:

    m = round(
        float(mach),
        8,
    )

    if m in represented:
        continue

    mask = (
        np.isclose(
            candidates[
                "Mach"
            ],
            mach,
        )
    )

    result = select_one(
        pd.Series(
            mask,
            index=candidates.index,
        ),
        f"S2_missing_M_{mach:.2f}",
        severity_weight=0.60,
    )

    save_selection_record(
        result
    )

    if result is not None:

        represented.add(
            m
        )


# Fill remaining slots up to 8 with global maximin/severity.
while len(selected) < 8:

    mask = pd.Series(
        True,
        index=candidates.index,
    )

    result = select_one(
        mask,
        "S2_global_fill",
        severity_weight=0.50,
    )

    save_selection_record(
        result
    )


if len(selected) != 8:
    raise RuntimeError(
        f"Stage 2 produced "
        f"{len(selected)} points, expected 8."
    )


# ============================================================
# STAGE 3 -> +12
#
# Ensure the alpha≈0.90 side is also represented across Mach.
# ============================================================

low_alpha_bins = [
    (
        "S3_lowalpha_lowM",
        0.25,
        0.30,
    ),

    (
        "S3_lowalpha_midlowM",
        0.35,
        0.40,
    ),

    (
        "S3_lowalpha_midhighM",
        0.45,
        0.45,
    ),

    (
        "S3_lowalpha_highM",
        0.50,
        0.55,
    ),
]


for label, lo, hi in low_alpha_bins:

    if len(selected) >= 12:
        break


    already_has_lowalpha = any(
        (
            lo - 1e-12
            <= float(
                candidates.iloc[i][
                    "Mach"
                ]
            )
            <= hi + 1e-12
        )
        and
        (
            float(
                candidates.iloc[i][
                    "alpha"
                ]
            )
            <= LOW_ALPHA_EDGE
        )
        for i in selected
    )


    if already_has_lowalpha:
        continue


    mask = (
        candidates[
            "Mach"
        ]
        .between(
            lo - 1e-12,
            hi + 1e-12,
        )
        &
        (
            candidates[
                "alpha"
            ]
            <= LOW_ALPHA_EDGE
        )
    )


    result = select_one(
        mask,
        label,
        severity_weight=0.45,
    )

    save_selection_record(
        result
    )


# Fill to 12 using balanced severity + maximin.
while len(selected) < 12:

    mask = pd.Series(
        True,
        index=candidates.index,
    )

    result = select_one(
        mask,
        "S3_global_fill",
        severity_weight=0.45,
    )

    save_selection_record(
        result
    )


if len(selected) != 12:
    raise RuntimeError(
        f"Stage 3 produced "
        f"{len(selected)} points, expected 12."
    )


selection = pd.DataFrame(
    records
)


# ============================================================
# SAVE NESTED SETS
# ============================================================

selection.to_csv(
    OUT
    / "C20B_V2_PROPOSED_12.csv",
    index=False,
)


selection.head(
    4
).to_csv(
    OUT
    / "C20B_V2_ADD4.csv",
    index=False,
)


selection.head(
    8
).to_csv(
    OUT
    / "C20B_V2_ADD8.csv",
    index=False,
)


selection.head(
    12
).to_csv(
    OUT
    / "C20B_V2_ADD12.csv",
    index=False,
)


# ============================================================
# BASIC VALIDATION
# ============================================================

validation_rows = []


for n in [
    4,
    8,
    12,
]:

    x = selection.head(
        n
    )

    validation_rows.append(
        {
            "design":
                f"B20+{n}",

            "n_new":
                n,

            "n_unique_M":
                int(
                    x[
                        "Mach"
                    ].nunique()
                ),

            "M_min":
                float(
                    x[
                        "Mach"
                    ].min()
                ),

            "M_max":
                float(
                    x[
                        "Mach"
                    ].max()
                ),

            "alpha_min":
                float(
                    x[
                        "alpha"
                    ].min()
                ),

            "alpha_max":
                float(
                    x[
                        "alpha"
                    ].max()
                ),

            "n_alpha_le_0p92":
                int(
                    (
                        x[
                            "alpha"
                        ]
                        <= LOW_ALPHA_EDGE
                    )
                    .sum()
                ),
        }
    )


validation = pd.DataFrame(
    validation_rows
)


validation.to_csv(
    OUT
    / "C20B_V2_SELECTION_SUMMARY.csv",
    index=False,
)


# ============================================================
# PRINT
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
    "C20B V2 — COVERAGE-CONSTRAINED SELECTION"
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
    "NESTED DESIGN SUMMARY"
)
print("=" * 180)

print(
    validation.to_string(
        index=False
    )
)


for n in [
    4,
    8,
    12,
]:

    print()
    print(
        "=" * 100
    )

    print(
        f"B20 + {n}"
    )

    print(
        "=" * 100
    )

    print(
        selection
        .head(n)
        [
            [
                "selection_rank",
                "stage_label",
                "global_index",
                "Mach",
                "alpha",
                "cr_ref",
                "ci_ref",
                "cr_abs_mean3",
                "c_rel_mean3",
                "distance_before_selection",
            ]
        ]
        .to_string(
            index=False
        )
    )


status = {
    "status":
        "PASS",

    "design":
        "coverage-constrained targeted B repair",

    "nested":
        True,

    "base_budget":
        20,

    "add4":
        selection.head(
            4
        )[
            "global_index"
        ].astype(int).tolist(),

    "add8":
        selection.head(
            8
        )[
            "global_index"
        ].astype(int).tolist(),

    "add12":
        selection.head(
            12
        )[
            "global_index"
        ].astype(int).tolist(),
}


(
    OUT
    / "C20B_V2_STATUS.json"
).write_text(
    json.dumps(
        status,
        indent=2,
    )
    + "\n"
)


print()
print(
    "Saved under:",
    OUT,
)
