#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(".")

AUDIT_ROOT = (
    ROOT
    / "results/learning/global_pinn"
    / "C18_strict_audit_v3"
)

ANCHOR_ROOT = (
    ROOT
    / "assets/anchors"
    / "C18_strict"
)

OUT = (
    ROOT
    / "results/learning/global_pinn"
    / "C19_spectral_diagnostics"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


SEEDS = [
    12345,
    23456,
    34567,
]

BUDGETS = {
    "A": list(
        range(25, 36)
    ),

    "B": list(
        range(5, 21)
    ),
}

FINAL_BUDGET = {
    "A": 35,
    "B": 20,
}


def run_name(
    branch,
    budget,
    seed,
):
    return (
        f"{branch}_"
        f"N{budget:03d}_"
        f"seed{seed}_"
        "steps10000"
    )


def pointwise_path(
    branch,
    budget,
    seed,
):
    return (
        AUDIT_ROOT
        / run_name(
            branch,
            budget,
            seed,
        )
        / "pointwise.csv"
    )


def anchor_path(
    branch,
    budget,
):
    return (
        ANCHOR_ROOT
        / (
            f"C12D_ANCHORS_{branch}_"
            f"N{budget:03d}.csv"
        )
    )


def read_pointwise(
    branch,
    budget,
    seed,
):

    path = pointwise_path(
        branch,
        budget,
        seed,
    )

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    df = pd.read_csv(
        path,
        low_memory=False,
    ).copy()

    required = {
        "global_index",
        "Mach",
        "alpha",
        "cr_ref",
        "ci_ref",
        "cr_pred",
        "ci_pred",
        "p_rel_l2",
        "overlap",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise RuntimeError(
            f"{path}: missing columns "
            f"{sorted(missing)}"
        )

    df[
        "global_index"
    ] = (
        df[
            "global_index"
        ]
        .astype(int)
    )

    df[
        "dc_abs"
    ] = np.hypot(
        df["cr_pred"]
        - df["cr_ref"],

        df["ci_pred"]
        - df["ci_ref"],
    )

    df[
        "c_ref_abs"
    ] = np.hypot(
        df["cr_ref"],
        df["ci_ref"],
    )

    df[
        "c_rel"
    ] = (
        df["dc_abs"]
        /
        np.maximum(
            df["c_ref_abs"],
            1.0e-15,
        )
    )

    df[
        "cr_abs_error"
    ] = np.abs(
        df["cr_pred"]
        - df["cr_ref"]
    )

    df[
        "ci_abs_error"
    ] = np.abs(
        df["ci_pred"]
        - df["ci_ref"]
    )

    return df


def read_anchor_ids(
    branch,
    budget,
):

    path = anchor_path(
        branch,
        budget,
    )

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    df = pd.read_csv(
        path,
        low_memory=False,
    )

    if (
        "global_index"
        not in df.columns
    ):
        raise RuntimeError(
            f"{path}: missing global_index"
        )

    return set(
        df[
            "global_index"
        ]
        .astype(int)
        .tolist()
    )


def region_masks(
    branch,
    df,
):

    if branch == "A":

        alpha = (
            df["alpha"]
            .to_numpy(
                dtype=float
            )
        )

        return {
            "all":
                np.ones(
                    len(df),
                    dtype=bool,
                ),

            "low_alpha_le_0p01":
                (
                    alpha
                    <= 0.0100000001
                ),

            "low_alpha_le_0p02":
                (
                    alpha
                    <= 0.0200000001
                ),
        }


    mach = (
        df["Mach"]
        .to_numpy(
            dtype=float
        )
    )

    alpha = (
        df["alpha"]
        .to_numpy(
            dtype=float
        )
    )

    ci_ref = (
        df["ci_ref"]
        .to_numpy(
            dtype=float
        )
    )

    bad_band = (
        (mach >= 0.25)
        &
        (mach <= 0.55)
        &
        (alpha >= 0.90)
    )


    return {
        "all":
            np.ones(
                len(df),
                dtype=bool,
            ),

        "high_alpha_ge_0p90":
            (
                alpha
                >= 0.90
            ),

        "bad_band_M0p25_0p55_a0p90plus":
            bad_band,

        "bad_band_neutral_ci_le_0p01":
            (
                bad_band
                &
                (
                    ci_ref
                    <= 0.01
                )
            ),
    }


def summarize(
    df,
    mask,
    anchor_ids,
):

    x = (
        df.loc[
            mask
        ]
        .copy()
    )

    if len(x) == 0:
        return None

    is_anchor = (
        x[
            "global_index"
        ]
        .isin(
            anchor_ids
        )
    )


    return {
        "n_points":
            int(
                len(x)
            ),

        "n_anchors_in_region":
            int(
                is_anchor.sum()
            ),

        "c_rel_mean":
            float(
                x[
                    "c_rel"
                ].mean()
            ),

        "c_rel_p95":
            float(
                x[
                    "c_rel"
                ].quantile(
                    0.95
                )
            ),

        "c_rel_max":
            float(
                x[
                    "c_rel"
                ].max()
            ),

        "n_c_rel_ge_5pct":
            int(
                (
                    x["c_rel"]
                    >= 0.05
                ).sum()
            ),

        "dc_abs_mean":
            float(
                x[
                    "dc_abs"
                ].mean()
            ),

        "dc_abs_max":
            float(
                x[
                    "dc_abs"
                ].max()
            ),

        "cr_mae":
            float(
                x[
                    "cr_abs_error"
                ].mean()
            ),

        "cr_max_abs":
            float(
                x[
                    "cr_abs_error"
                ].max()
            ),

        "ci_mae":
            float(
                x[
                    "ci_abs_error"
                ].mean()
            ),

        "ci_max_abs":
            float(
                x[
                    "ci_abs_error"
                ].max()
            ),

        "p_rel_l2_mean":
            float(
                x[
                    "p_rel_l2"
                ].mean()
            ),

        "p_rel_l2_max":
            float(
                x[
                    "p_rel_l2"
                ].max()
            ),

        "overlap_min":
            float(
                x[
                    "overlap"
                ].min()
            ),
    }


# ============================================================
# 1) TARGET-REGION PERFORMANCE VS BUDGET
# ============================================================

region_rows = []


for branch in [
    "A",
    "B",
]:

    for budget in BUDGETS[
        branch
    ]:

        anchor_ids = (
            read_anchor_ids(
                branch,
                budget,
            )
        )

        for seed in SEEDS:

            df = (
                read_pointwise(
                    branch,
                    budget,
                    seed,
                )
            )

            for (
                region,
                mask,
            ) in region_masks(
                branch,
                df,
            ).items():

                result = summarize(
                    df,
                    mask,
                    anchor_ids,
                )

                if result is None:
                    continue

                region_rows.append(
                    {
                        "branch":
                            branch,

                        "budget":
                            budget,

                        "seed":
                            seed,

                        "region":
                            region,

                        **result,
                    }
                )


region_df = pd.DataFrame(
    region_rows
)

region_df.to_csv(
    OUT
    / "C19_REGION_PER_SEED.csv",
    index=False,
)


rows = []


for (
    branch,
    budget,
    region,
), g in region_df.groupby(
    [
        "branch",
        "budget",
        "region",
    ],
    sort=True,
):

    rows.append(
        {
            "branch":
                branch,

            "budget":
                int(
                    budget
                ),

            "region":
                region,

            "n_points":
                int(
                    g[
                        "n_points"
                    ].iloc[0]
                ),

            "n_anchors_in_region":
                int(
                    g[
                        "n_anchors_in_region"
                    ].iloc[0]
                ),

            "c_rel_mean_mean3":
                float(
                    g[
                        "c_rel_mean"
                    ].mean()
                ),

            "c_rel_mean_worst":
                float(
                    g[
                        "c_rel_mean"
                    ].max()
                ),

            "c_rel_max_worst":
                float(
                    g[
                        "c_rel_max"
                    ].max()
                ),

            "n_c_rel_ge_5pct_worst":
                int(
                    g[
                        "n_c_rel_ge_5pct"
                    ].max()
                ),

            "dc_abs_mean_mean3":
                float(
                    g[
                        "dc_abs_mean"
                    ].mean()
                ),

            "dc_abs_max_worst":
                float(
                    g[
                        "dc_abs_max"
                    ].max()
                ),

            "cr_mae_mean3":
                float(
                    g[
                        "cr_mae"
                    ].mean()
                ),

            "cr_max_abs_worst":
                float(
                    g[
                        "cr_max_abs"
                    ].max()
                ),

            "ci_mae_mean3":
                float(
                    g[
                        "ci_mae"
                    ].mean()
                ),

            "ci_max_abs_worst":
                float(
                    g[
                        "ci_max_abs"
                    ].max()
                ),

            "p_rel_l2_mean_mean3":
                float(
                    g[
                        "p_rel_l2_mean"
                    ].mean()
                ),

            "p_rel_l2_max_worst":
                float(
                    g[
                        "p_rel_l2_max"
                    ].max()
                ),

            "overlap_min_worst":
                float(
                    g[
                        "overlap_min"
                    ].min()
                ),
        }
    )


region_agg = pd.DataFrame(
    rows
)

region_agg.to_csv(
    OUT
    / "C19_REGION_3SEED_BY_BUDGET.csv",
    index=False,
)


# ============================================================
# 2) FINAL BUDGET:
#    DISTANCE TO NEAREST ANCHOR
# ============================================================

pointwise_geometry = []
anchor_vs_rows = []
distance_bin_rows = []
anchor_catalog_rows = []


distance_edges = [
    -np.inf,
    0.01,
    0.025,
    0.05,
    0.10,
    0.20,
    np.inf,
]

distance_labels = [
    "<=0.01",
    "0.01-0.025",
    "0.025-0.05",
    "0.05-0.10",
    "0.10-0.20",
    ">0.20",
]


for branch in [
    "A",
    "B",
]:

    budget = (
        FINAL_BUDGET[
            branch
        ]
    )

    anchor_ids = (
        read_anchor_ids(
            branch,
            budget,
        )
    )

    base = (
        read_pointwise(
            branch,
            budget,
            SEEDS[0],
        )
    )


    mach_min = float(
        base[
            "Mach"
        ].min()
    )

    mach_max = float(
        base[
            "Mach"
        ].max()
    )

    alpha_min = float(
        base[
            "alpha"
        ].min()
    )

    alpha_max = float(
        base[
            "alpha"
        ].max()
    )


    mach_scale = max(
        mach_max
        - mach_min,
        1.0e-15,
    )

    alpha_scale = max(
        alpha_max
        - alpha_min,
        1.0e-15,
    )


    anchor_base = (
        base[
            base[
                "global_index"
            ]
            .isin(
                anchor_ids
            )
        ]
        .copy()
    )


    if len(
        anchor_base
    ) != budget:

        raise RuntimeError(
            f"{branch}{budget}: "
            f"expected {budget} anchors, "
            f"found {len(anchor_base)}"
        )


    anchor_points = (
        np.column_stack(
            [
                (
                    anchor_base[
                        "Mach"
                    ].to_numpy(
                        dtype=float
                    )
                    - mach_min
                )
                / mach_scale,

                (
                    anchor_base[
                        "alpha"
                    ].to_numpy(
                        dtype=float
                    )
                    - alpha_min
                )
                / alpha_scale,
            ]
        )
    )


    all_points = (
        np.column_stack(
            [
                (
                    base[
                        "Mach"
                    ].to_numpy(
                        dtype=float
                    )
                    - mach_min
                )
                / mach_scale,

                (
                    base[
                        "alpha"
                    ].to_numpy(
                        dtype=float
                    )
                    - alpha_min
                )
                / alpha_scale,
            ]
        )
    )


    dist_matrix = np.sqrt(
        (
            (
                all_points[
                    :,
                    None,
                    :
                ]
                -
                anchor_points[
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


    nearest_index = (
        np.argmin(
            dist_matrix,
            axis=1,
        )
    )

    nearest_distance = (
        dist_matrix[
            np.arange(
                len(base)
            ),
            nearest_index,
        ]
    )


    anchor_gid_array = (
        anchor_base[
            "global_index"
        ]
        .to_numpy(
            dtype=int
        )
    )

    anchor_M_array = (
        anchor_base[
            "Mach"
        ]
        .to_numpy(
            dtype=float
        )
    )

    anchor_alpha_array = (
        anchor_base[
            "alpha"
        ]
        .to_numpy(
            dtype=float
        )
    )


    nearest_gid = (
        anchor_gid_array[
            nearest_index
        ]
    )

    nearest_M = (
        anchor_M_array[
            nearest_index
        ]
    )

    nearest_alpha = (
        anchor_alpha_array[
            nearest_index
        ]
    )


    # --------------------------------------------
    # Anchor catalog
    # --------------------------------------------

    for _, row in (
        anchor_base
        .sort_values(
            [
                "Mach",
                "alpha",
            ]
        )
        .iterrows()
    ):

        if branch == "A":

            target = bool(
                row[
                    "alpha"
                ]
                <= 0.02
            )

        else:

            target = bool(
                0.25
                <= row[
                    "Mach"
                ]
                <= 0.55

                and

                row[
                    "alpha"
                ]
                >= 0.90
            )


        anchor_catalog_rows.append(
            {
                "branch":
                    branch,

                "budget":
                    budget,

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

                "in_target_region":
                    target,
            }
        )


    # --------------------------------------------
    # Per seed
    # --------------------------------------------

    geometry = pd.DataFrame(
        {
            "global_index":
                base[
                    "global_index"
                ]
                .to_numpy(
                    dtype=int
                ),

            "nearest_anchor_gid":
                nearest_gid,

            "nearest_anchor_M":
                nearest_M,

            "nearest_anchor_alpha":
                nearest_alpha,

            "nearest_anchor_distance_norm":
                nearest_distance,
        }
    )


    for seed in SEEDS:

        df = (
            read_pointwise(
                branch,
                budget,
                seed,
            )
        )


        df = df.merge(
            geometry,
            on="global_index",
            how="left",
            validate="one_to_one",
        )


        df[
            "is_anchor"
        ] = (
            df[
                "global_index"
            ]
            .isin(
                anchor_ids
            )
        )


        if branch == "A":

            df[
                "target_region"
            ] = (
                df[
                    "alpha"
                ]
                <= 0.02
            )

        else:

            df[
                "target_region"
            ] = (
                df[
                    "Mach"
                ]
                .between(
                    0.25,
                    0.55,
                )
                &
                (
                    df[
                        "alpha"
                    ]
                    >= 0.90
                )
            )


        keep = [
            "global_index",
            "Mach",
            "alpha",
            "cr_ref",
            "ci_ref",
            "cr_pred",
            "ci_pred",
            "dc_abs",
            "c_rel",
            "cr_abs_error",
            "ci_abs_error",
            "p_rel_l2",
            "overlap",
            "is_anchor",
            "target_region",
            "nearest_anchor_gid",
            "nearest_anchor_M",
            "nearest_anchor_alpha",
            "nearest_anchor_distance_norm",
        ]


        compact = (
            df[
                keep
            ]
            .copy()
        )

        compact.insert(
            0,
            "seed",
            seed,
        )

        compact.insert(
            0,
            "budget",
            budget,
        )

        compact.insert(
            0,
            "branch",
            branch,
        )

        pointwise_geometry.append(
            compact
        )


        subsets = {
            "anchors":
                df[
                    "is_anchor"
                ],

            "nonanchors":
                ~df[
                    "is_anchor"
                ],

            "target_region_all":
                df[
                    "target_region"
                ],

            "target_region_anchors":
                (
                    df[
                        "target_region"
                    ]
                    &
                    df[
                        "is_anchor"
                    ]
                ),

            "target_region_nonanchors":
                (
                    df[
                        "target_region"
                    ]
                    &
                    ~df[
                        "is_anchor"
                    ]
                ),
        }


        for (
            subset_name,
            mask,
        ) in subsets.items():

            x = (
                df.loc[
                    mask
                ]
            )

            if len(x) == 0:
                continue


            anchor_vs_rows.append(
                {
                    "branch":
                        branch,

                    "budget":
                        budget,

                    "seed":
                        seed,

                    "subset":
                        subset_name,

                    "n":
                        int(
                            len(x)
                        ),

                    "c_rel_mean":
                        float(
                            x[
                                "c_rel"
                            ].mean()
                        ),

                    "c_rel_p95":
                        float(
                            x[
                                "c_rel"
                            ].quantile(
                                0.95
                            )
                        ),

                    "c_rel_max":
                        float(
                            x[
                                "c_rel"
                            ].max()
                        ),

                    "dc_abs_mean":
                        float(
                            x[
                                "dc_abs"
                            ].mean()
                        ),

                    "dc_abs_max":
                        float(
                            x[
                                "dc_abs"
                            ].max()
                        ),

                    "cr_mae":
                        float(
                            x[
                                "cr_abs_error"
                            ].mean()
                        ),

                    "cr_max_abs":
                        float(
                            x[
                                "cr_abs_error"
                            ].max()
                        ),

                    "ci_mae":
                        float(
                            x[
                                "ci_abs_error"
                            ].mean()
                        ),

                    "ci_max_abs":
                        float(
                            x[
                                "ci_abs_error"
                            ].max()
                        ),

                    "p_rel_l2_mean":
                        float(
                            x[
                                "p_rel_l2"
                            ].mean()
                        ),

                    "p_rel_l2_max":
                        float(
                            x[
                                "p_rel_l2"
                            ].max()
                        ),

                    "overlap_min":
                        float(
                            x[
                                "overlap"
                            ].min()
                        ),
                }
            )


        nonanchors = (
            df[
                ~df[
                    "is_anchor"
                ]
            ]
            .copy()
        )


        nonanchors[
            "distance_bin"
        ] = pd.cut(
            nonanchors[
                "nearest_anchor_distance_norm"
            ],
            bins=distance_edges,
            labels=distance_labels,
            include_lowest=True,
        )


        for (
            label,
            x,
        ) in nonanchors.groupby(
            "distance_bin",
            observed=True,
        ):

            if len(x) == 0:
                continue


            distance_bin_rows.append(
                {
                    "branch":
                        branch,

                    "budget":
                        budget,

                    "seed":
                        seed,

                    "distance_bin":
                        str(label),

                    "n":
                        int(
                            len(x)
                        ),

                    "distance_mean":
                        float(
                            x[
                                "nearest_anchor_distance_norm"
                            ].mean()
                        ),

                    "c_rel_mean":
                        float(
                            x[
                                "c_rel"
                            ].mean()
                        ),

                    "c_rel_p95":
                        float(
                            x[
                                "c_rel"
                            ].quantile(
                                0.95
                            )
                        ),

                    "c_rel_max":
                        float(
                            x[
                                "c_rel"
                            ].max()
                        ),

                    "dc_abs_mean":
                        float(
                            x[
                                "dc_abs"
                            ].mean()
                        ),

                    "dc_abs_max":
                        float(
                            x[
                                "dc_abs"
                            ].max()
                        ),

                    "cr_mae":
                        float(
                            x[
                                "cr_abs_error"
                            ].mean()
                        ),

                    "cr_max_abs":
                        float(
                            x[
                                "cr_abs_error"
                            ].max()
                        ),

                    "ci_mae":
                        float(
                            x[
                                "ci_abs_error"
                            ].mean()
                        ),

                    "ci_max_abs":
                        float(
                            x[
                                "ci_abs_error"
                            ].max()
                        ),
                }
            )


pointwise_geometry = pd.concat(
    pointwise_geometry,
    ignore_index=True,
)

pointwise_geometry.to_csv(
    OUT
    / "C19_FINAL_POINTWISE_WITH_ANCHOR_DISTANCE.csv",
    index=False,
)


anchor_vs = pd.DataFrame(
    anchor_vs_rows
)

anchor_vs.to_csv(
    OUT
    / "C19_FINAL_ANCHOR_VS_NONANCHOR.csv",
    index=False,
)


distance_bins = pd.DataFrame(
    distance_bin_rows
)

distance_bins.to_csv(
    OUT
    / "C19_FINAL_DISTANCE_BINS.csv",
    index=False,
)


anchor_catalog = pd.DataFrame(
    anchor_catalog_rows
)

anchor_catalog.to_csv(
    OUT
    / "C19_FINAL_ANCHOR_CATALOG.csv",
    index=False,
)


# ============================================================
# 3) DISTANCE / ERROR CORRELATION
# ============================================================

corr_rows = []


for (
    branch,
    seed,
), g in pointwise_geometry.groupby(
    [
        "branch",
        "seed",
    ],
    sort=True,
):

    non = (
        g[
            ~g[
                "is_anchor"
            ]
        ]
    )


    corr_rows.append(
        {
            "branch":
                branch,

            "seed":
                int(
                    seed
                ),

            "spearman_dist_vs_c_rel":
                float(
                    non[
                        "nearest_anchor_distance_norm"
                    ].corr(
                        non[
                            "c_rel"
                        ],
                        method="spearman",
                    )
                ),

            "spearman_dist_vs_dc_abs":
                float(
                    non[
                        "nearest_anchor_distance_norm"
                    ].corr(
                        non[
                            "dc_abs"
                        ],
                        method="spearman",
                    )
                ),

            "spearman_dist_vs_cr_abs":
                float(
                    non[
                        "nearest_anchor_distance_norm"
                    ].corr(
                        non[
                            "cr_abs_error"
                        ],
                        method="spearman",
                    )
                ),

            "spearman_dist_vs_ci_abs":
                float(
                    non[
                        "nearest_anchor_distance_norm"
                    ].corr(
                        non[
                            "ci_abs_error"
                        ],
                        method="spearman",
                    )
                ),
        }
    )


corr_df = pd.DataFrame(
    corr_rows
)

corr_df.to_csv(
    OUT
    / "C19_DISTANCE_ERROR_CORRELATION.csv",
    index=False,
)


# ============================================================
# 4) CROSS-SEED CONSENSUS
# ============================================================

consensus_rows = []


for branch in [
    "A",
    "B",
]:

    budget = (
        FINAL_BUDGET[
            branch
        ]
    )

    g = (
        pointwise_geometry[
            (
                pointwise_geometry[
                    "branch"
                ]
                == branch
            )
            &
            (
                pointwise_geometry[
                    "budget"
                ]
                == budget
            )
        ]
        .copy()
    )


    agg = (
        g.groupby(
            [
                "global_index",
                "Mach",
                "alpha",
                "cr_ref",
                "ci_ref",
            ],
            as_index=False,
        )
        .agg(
            c_rel_mean3=(
                "c_rel",
                "mean",
            ),

            c_rel_max3=(
                "c_rel",
                "max",
            ),

            dc_abs_mean3=(
                "dc_abs",
                "mean",
            ),

            dc_abs_max3=(
                "dc_abs",
                "max",
            ),

            cr_abs_mean3=(
                "cr_abs_error",
                "mean",
            ),

            cr_abs_max3=(
                "cr_abs_error",
                "max",
            ),

            ci_abs_mean3=(
                "ci_abs_error",
                "mean",
            ),

            ci_abs_max3=(
                "ci_abs_error",
                "max",
            ),

            p_rel_l2_mean3=(
                "p_rel_l2",
                "mean",
            ),

            p_rel_l2_max3=(
                "p_rel_l2",
                "max",
            ),

            overlap_min3=(
                "overlap",
                "min",
            ),

            n_seeds_ge_5pct=(
                "c_rel",
                lambda x:
                    int(
                        np.sum(
                            np.asarray(x)
                            >= 0.05
                        )
                    ),
            ),

            nearest_anchor_distance_norm=(
                "nearest_anchor_distance_norm",
                "first",
            ),

            nearest_anchor_gid=(
                "nearest_anchor_gid",
                "first",
            ),

            is_anchor=(
                "is_anchor",
                "first",
            ),

            target_region=(
                "target_region",
                "first",
            ),
        )
    )


    agg.insert(
        0,
        "budget",
        budget,
    )

    agg.insert(
        0,
        "branch",
        branch,
    )


    consensus_rows.append(
        agg
    )


consensus = pd.concat(
    consensus_rows,
    ignore_index=True,
)

consensus.to_csv(
    OUT
    / "C19_FINAL_CROSSSEED_CONSENSUS.csv",
    index=False,
)


worst = (
    consensus
    .sort_values(
        [
            "branch",
            "c_rel_mean3",
        ],
        ascending=[
            True,
            False,
        ],
    )
    .groupby(
        "branch",
        group_keys=False,
    )
    .head(100)
)


worst.to_csv(
    OUT
    / "C19_FINAL_TOP100_WORST_CROSSSEED.csv",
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
print("=" * 160)
print(
    "C19 — TARGET REGION VS BUDGET"
)
print("=" * 160)


regions = {
    "A":
        "low_alpha_le_0p02",

    "B":
        "bad_band_M0p25_0p55_a0p90plus",
}


for branch in [
    "A",
    "B",
]:

    region = (
        regions[
            branch
        ]
    )

    x = (
        region_agg[
            (
                region_agg[
                    "branch"
                ]
                == branch
            )
            &
            (
                region_agg[
                    "region"
                ]
                == region
            )
        ]
    )


    print()
    print(
        f"[{branch}] {region}"
    )

    print(
        x[
            [
                "budget",
                "n_anchors_in_region",
                "c_rel_mean_mean3",
                "c_rel_max_worst",
                "dc_abs_mean_mean3",
                "dc_abs_max_worst",
                "cr_mae_mean3",
                "cr_max_abs_worst",
                "p_rel_l2_mean_mean3",
                "overlap_min_worst",
            ]
        ]
        .to_string(
            index=False
        )
    )


print()
print("=" * 160)
print(
    "C19 — FINAL BUDGET: "
    "ANCHORS VS NON-ANCHORS"
)
print("=" * 160)

print(
    anchor_vs.to_string(
        index=False
    )
)


print()
print("=" * 160)
print(
    "C19 — DISTANCE / ERROR CORRELATION"
)
print("=" * 160)

print(
    corr_df.to_string(
        index=False
    )
)


print()
print("=" * 160)
print(
    "C19 — ANCHORS LOCATED IN TARGET REGIONS"
)
print("=" * 160)

print(
    anchor_catalog[
        anchor_catalog[
            "in_target_region"
        ]
    ]
    .to_string(
        index=False
    )
)


print()
print("=" * 160)
print(
    "C19 — TOP 20 WORST POINTS "
    "ACROSS THE 3 SEEDS"
)
print("=" * 160)


for branch in [
    "A",
    "B",
]:

    x = (
        consensus[
            consensus[
                "branch"
            ]
            == branch
        ]
        .sort_values(
            "c_rel_mean3",
            ascending=False,
        )
        .head(20)
    )


    print()
    print(
        f"[{branch}]"
    )

    print(
        x[
            [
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
                "ci_abs_mean3",
                "p_rel_l2_mean3",
                "overlap_min3",
                "nearest_anchor_distance_norm",
                "nearest_anchor_gid",
                "is_anchor",
                "target_region",
                "n_seeds_ge_5pct",
            ]
        ]
        .to_string(
            index=False
        )
    )


status = {
    "status":
        "PASS",

    "audit":
        "C19 anchor geometry and spectral-head diagnostics",
}


(
    OUT
    / "C19A_STATUS.json"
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
