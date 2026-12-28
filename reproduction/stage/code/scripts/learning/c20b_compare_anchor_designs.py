#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(".")

C19 = (
    ROOT
    / "results/learning/global_pinn"
    / "C19_spectral_diagnostics"
)

V1 = (
    ROOT
    / "results/learning/global_pinn"
    / "C20B_targeted_anchor_audit"
)

V2 = (
    ROOT
    / "results/learning/global_pinn"
    / "C20B_targeted_anchor_audit_v2"
)

OUT = V2


consensus = pd.read_csv(
    C19
    / "C19_FINAL_CROSSSEED_CONSENSUS.csv",
    low_memory=False,
)

catalog = pd.read_csv(
    C19
    / "C19_FINAL_ANCHOR_CATALOG.csv",
    low_memory=False,
)


b = (
    consensus[
        (consensus["branch"] == "B")
        &
        (consensus["budget"] == 20)
    ]
    .copy()
)


existing = (
    catalog[
        (catalog["branch"] == "B")
        &
        (catalog["budget"] == 20)
    ]
    .copy()
)


target = (
    b[
        b["Mach"].between(
            0.25,
            0.55,
        )
        &
        (
            b[
                "alpha"
            ]
            >= 0.90
        )
    ]
    .copy()
)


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

target_xy = coords(
    target
)


def load_design(
    version,
    n,
):

    if version == "V1":

        path = (
            V1
            / f"C20B_PROPOSED_ADD{n}.csv"
        )

    else:

        path = (
            V2
            / f"C20B_V2_ADD{n}.csv"
        )


    if not path.exists():
        return None


    return pd.read_csv(
        path,
        low_memory=False,
    )


def nearest_stats(
    extra,
):

    if extra is None:
        supervised = existing_xy

    else:

        extra_xy = coords(
            extra
        )

        supervised = np.vstack(
            [
                existing_xy,
                extra_xy,
            ]
        )


    dmat = np.sqrt(
        (
            (
                target_xy[:, None, :]
                -
                supervised[None, :, :]
            )
            ** 2
        ).sum(axis=2)
    )


    d = dmat.min(
        axis=1
    )


    severity = (
        target[
            "cr_abs_mean3"
        ]
        .to_numpy(float)
    )


    weighted_mean = float(
        np.sum(
            d
            * severity
        )
        /
        np.sum(
            severity
        )
    )


    return {
        "mean_distance":
            float(
                np.mean(d)
            ),

        "p95_distance":
            float(
                np.quantile(
                    d,
                    0.95,
                )
            ),

        "max_distance":
            float(
                np.max(d)
            ),

        "error_weighted_mean_distance":
            weighted_mean,
    }


def min_pairwise(
    x,
):

    if x is None or len(x) < 2:
        return np.nan


    xy = coords(
        x
    )


    d = np.sqrt(
        (
            (
                xy[:, None, :]
                -
                xy[None, :, :]
            )
            ** 2
        ).sum(axis=2)
    )


    np.fill_diagonal(
        d,
        np.inf,
    )


    return float(
        np.min(d)
    )


rows = []


# Baseline
stats = nearest_stats(
    None
)

rows.append(
    {
        "design":
            "B20",

        "n_new":
            0,

        "n_unique_M":
            0,

        "M_min":
            np.nan,

        "M_max":
            np.nan,

        "alpha_min":
            np.nan,

        "alpha_max":
            np.nan,

        "n_alpha_le_0p92":
            0,

        "min_pairwise_new":
            np.nan,

        **stats,
    }
)


for version in [
    "V1",
    "V2",
]:

    for n in [
        4,
        8,
        12,
    ]:

        x = load_design(
            version,
            n,
        )

        if x is None:
            continue


        stats = nearest_stats(
            x
        )


        rows.append(
            {
                "design":
                    f"{version}_B20+{n}",

                "n_new":
                    int(
                        len(x)
                    ),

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
                            <= 0.92
                        ).sum()
                    ),

                "min_pairwise_new":
                    min_pairwise(
                        x
                    ),

                **stats,
            }
        )


comparison = pd.DataFrame(
    rows
)


comparison.to_csv(
    OUT
    / "C20B_V1_V2_DESIGN_COMPARISON.csv",
    index=False,
)


# ============================================================
# PER-MACH COVERAGE FOR V2
# ============================================================

per_mach_rows = []


for n in [
    4,
    8,
    12,
]:

    extra = load_design(
        "V2",
        n,
    )


    supervised = np.vstack(
        [
            existing_xy,
            coords(
                extra
            ),
        ]
    )


    dmat = np.sqrt(
        (
            (
                target_xy[:, None, :]
                -
                supervised[None, :, :]
            )
            ** 2
        ).sum(axis=2)
    )


    d = dmat.min(
        axis=1
    )


    temp = target.copy()

    temp[
        "nearest_distance"
    ] = d


    for mach, g in temp.groupby(
        "Mach",
        sort=True,
    ):

        n_selected_here = int(
            np.sum(
                np.isclose(
                    extra[
                        "Mach"
                    ].to_numpy(float),
                    float(mach),
                )
            )
        )


        per_mach_rows.append(
            {
                "design":
                    f"B20+{n}",

                "Mach":
                    float(
                        mach
                    ),

                "n_new_anchors_at_M":
                    n_selected_here,

                "n_target_points":
                    int(
                        len(g)
                    ),

                "mean_nearest_distance":
                    float(
                        g[
                            "nearest_distance"
                        ].mean()
                    ),

                "max_nearest_distance":
                    float(
                        g[
                            "nearest_distance"
                        ].max()
                    ),

                "mean_cr_abs_error":
                    float(
                        g[
                            "cr_abs_mean3"
                        ].mean()
                    ),
            }
        )


per_mach = pd.DataFrame(
    per_mach_rows
)


per_mach.to_csv(
    OUT
    / "C20B_V2_COVERAGE_BY_MACH.csv",
    index=False,
)


pd.set_option(
    "display.max_columns",
    None,
)

pd.set_option(
    "display.width",
    220,
)


print()
print("=" * 170)
print(
    "C20B — V1 vs V2 DESIGN COMPARISON"
)
print("=" * 170)

print(
    comparison.to_string(
        index=False
    )
)


print()
print("=" * 170)
print(
    "C20B V2 — COVERAGE BY MACH"
)
print("=" * 170)

print(
    per_mach.to_string(
        index=False
    )
)


print()
print(
    "Saved:"
)

print(
    OUT
    / "C20B_V1_V2_DESIGN_COMPARISON.csv"
)

print(
    OUT
    / "C20B_V2_COVERAGE_BY_MACH.csv"
)
