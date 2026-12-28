#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

INPUT = (
    ROOT
    / "results/learning/anchor_design/"
    / "C12a/C12A_NODE_COMPLEXITY.csv"
)

OUTDIR = (
    ROOT
    / "results/learning/anchor_design/C12b"
)

BUDGETS = [
    16,
    24,
    32,
    48,
    64,
    96,
    128,
]

# Weighted farthest-point sampling:
#
# Geometry remains dominant.
# Complexity only biases the choice among geometrically useful points.
COMPLEXITY_WEIGHT = 0.75
BOUNDARY_BOOST = 0.15
SONIC_BOOST = 0.10

TOP_COMPLEXITY_FRACTION = 0.05


def normalized_coordinates(g):

    M = g["Mach"].to_numpy(dtype=float)
    a = g["alpha"].to_numpy(dtype=float)

    Mmin = M.min()
    Mmax = M.max()

    amin = a.min()
    amax = a.max()

    Mn = (
        (M - Mmin)
        / (Mmax - Mmin)
    )

    an = (
        (a - amin)
        / (amax - amin)
    )

    return (
        np.column_stack([Mn, an]),
        {
            "M_min": float(Mmin),
            "M_max": float(Mmax),
            "alpha_min": float(amin),
            "alpha_max": float(amax),
        },
    )


def nearest_to_target(
    coords,
    target,
):

    target = np.asarray(
        target,
        dtype=float,
    )

    d2 = np.sum(
        (coords - target) ** 2,
        axis=1,
    )

    return int(
        np.argmin(d2)
    )


def add_unique(
    selected,
    reasons,
    index,
    reason,
):

    if index not in selected:

        selected.append(index)
        reasons[index] = reason

        return True

    return False


def spatially_separated_best(
    g,
    coords,
    metric,
    selected,
    min_distance=0.08,
):

    order = np.argsort(
        -g[metric].to_numpy(
            dtype=float
        )
    )

    for idx in order:

        if idx in selected:
            continue

        if selected:

            d = np.sqrt(
                np.sum(
                    (
                        coords[selected]
                        - coords[idx]
                    ) ** 2,
                    axis=1,
                )
            )

            if d.min() < min_distance:
                continue

        return int(idx)

    # Fallback if every top point is close to an existing sentinel.
    for idx in order:

        if idx not in selected:
            return int(idx)

    raise RuntimeError(
        f"No available candidate for {metric}"
    )


def build_mandatory_seeds(
    g,
    coords,
    geometry,
):

    selected = []
    reasons = {}

    # ---------------------------------------------------------
    # Geometric sentinels
    #
    # These are nearest feasible points on the actual branch
    # support. They therefore remain valid even for an
    # irregular/non-rectangular support.
    # ---------------------------------------------------------

    targets = [
        (0.0, 0.0, "geometry_corner_lowM_lowa"),
        (0.0, 1.0, "geometry_corner_lowM_higha"),
        (1.0, 0.0, "geometry_corner_highM_lowa"),
        (1.0, 1.0, "geometry_corner_highM_higha"),
        (0.5, 0.5, "geometry_center"),
    ]

    for x, y, reason in targets:

        idx = nearest_to_target(
            coords,
            [x, y],
        )

        add_unique(
            selected,
            reasons,
            idx,
            reason,
        )

    # ---------------------------------------------------------
    # Sonic sentinels
    # ---------------------------------------------------------

    Mmin = geometry["M_min"]
    Mmax = geometry["M_max"]

    if Mmin <= 1.0 <= Mmax:

        sonic_x = (
            (1.0 - Mmin)
            / (Mmax - Mmin)
        )

        for y, name in [
            (
                0.05,
                "sonic_low_alpha",
            ),
            (
                0.50,
                "sonic_mid_alpha",
            ),
            (
                0.95,
                "sonic_high_alpha",
            ),
        ]:

            idx = nearest_to_target(
                coords,
                [sonic_x, y],
            )

            add_unique(
                selected,
                reasons,
                idx,
                name,
            )

    # ---------------------------------------------------------
    # Complexity sentinels
    #
    # Explicitly represent the three different notions of
    # difficulty measured by C12a.
    # ---------------------------------------------------------

    complexity_metrics = [
        (
            "modal_rel_l2_max_rank",
            "modal_complexity_sentinel",
        ),
        (
            "spectral_grad_max_rank",
            "spectral_gradient_sentinel",
        ),
        (
            "curvature_max_rank",
            "spectral_curvature_sentinel",
        ),
    ]

    for metric, reason in complexity_metrics:

        idx = spatially_separated_best(
            g,
            coords,
            metric,
            selected,
            min_distance=0.08,
        )

        add_unique(
            selected,
            reasons,
            idx,
            reason,
        )

    return selected, reasons


def update_nearest_distance(
    coords,
    selected_index,
    nearest_distance,
):

    d = np.sqrt(
        np.sum(
            (
                coords
                - coords[selected_index]
            ) ** 2,
            axis=1,
        )
    )

    return np.minimum(
        nearest_distance,
        d,
    )


def build_anchor_order(
    branch,
    g,
):

    # Stable deterministic ordering before all selections.
    g = (
        g
        .sort_values(
            "global_index"
        )
        .reset_index(drop=True)
        .copy()
    )

    coords, geometry = (
        normalized_coordinates(g)
    )

    selected, reasons = (
        build_mandatory_seeds(
            g,
            coords,
            geometry,
        )
    )

    if len(selected) > min(BUDGETS):

        raise RuntimeError(
            f"{branch}: mandatory seed count "
            f"{len(selected)} exceeds smallest "
            f"budget {min(BUDGETS)}."
        )

    n = len(g)

    nearest_distance = np.full(
        n,
        np.inf,
        dtype=float,
    )

    for idx in selected:

        nearest_distance = (
            update_nearest_distance(
                coords,
                idx,
                nearest_distance,
            )
        )

    selected_set = set(
        selected
    )

    complexity = g[
        "diagnostic_complexity_score"
    ].to_numpy(
        dtype=float
    )

    boundary = g[
        "support_boundary"
    ].astype(bool).to_numpy()

    sonic = g[
        "near_sonic"
    ].astype(bool).to_numpy()

    max_budget = max(
        BUDGETS
    )

    while len(selected) < max_budget:

        priority = (
            nearest_distance
            *
            (
                1.0
                +
                COMPLEXITY_WEIGHT
                * complexity
                +
                BOUNDARY_BOOST
                * boundary.astype(float)
                +
                SONIC_BOOST
                * sonic.astype(float)
            )
        )

        if selected_set:

            priority[
                list(selected_set)
            ] = -np.inf

        idx = int(
            np.argmax(priority)
        )

        if not np.isfinite(
            priority[idx]
        ):
            raise RuntimeError(
                f"{branch}: no FPS candidate."
            )

        selected.append(
            idx
        )

        selected_set.add(
            idx
        )

        reasons[idx] = (
            "weighted_farthest_point"
        )

        nearest_distance = (
            update_nearest_distance(
                coords,
                idx,
                nearest_distance,
            )
        )

    records = []

    for order, idx in enumerate(
        selected,
        start=1,
    ):

        row = g.iloc[idx]

        records.append(
            {
                "branch":
                    branch,

                "anchor_order":
                    order,

                "global_index":
                    int(
                        row["global_index"]
                    ),

                "Mach":
                    float(
                        row["Mach"]
                    ),

                "alpha":
                    float(
                        row["alpha"]
                    ),

                "cr_ref":
                    float(
                        row["cr_final"]
                    ),

                "ci_ref":
                    float(
                        row["ci_final"]
                    ),

                "selection_reason":
                    reasons[idx],

                "diagnostic_complexity_score":
                    float(
                        row[
                            "diagnostic_complexity_score"
                        ]
                    ),

                "modal_rel_l2_max":
                    float(
                        row[
                            "modal_rel_l2_max"
                        ]
                    ),

                "spectral_grad_max":
                    float(
                        row[
                            "spectral_grad_max"
                        ]
                    ),

                "curvature_max":
                    float(
                        row[
                            "curvature_max"
                        ]
                    ),

                "near_sonic":
                    bool(
                        row["near_sonic"]
                    ),

                "low_alpha":
                    bool(
                        row["low_alpha"]
                    ),

                "support_boundary":
                    bool(
                        row[
                            "support_boundary"
                        ]
                    ),
            }
        )

    return (
        pd.DataFrame(records),
        g,
        coords,
        geometry,
    )


def coverage_metrics(
    branch,
    budget,
    order,
    g,
    coords,
):

    selected_rows = (
        order[
            order["anchor_order"]
            <= budget
        ]
    )

    gid_to_idx = {
        int(gid): i
        for i, gid
        in enumerate(
            g["global_index"]
        )
    }

    selected_idx = [
        gid_to_idx[int(gid)]
        for gid
        in selected_rows[
            "global_index"
        ]
    ]

    nearest = np.full(
        len(g),
        np.inf,
        dtype=float,
    )

    for idx in selected_idx:

        nearest = (
            update_nearest_distance(
                coords,
                idx,
                nearest,
            )
        )

    complexity = g[
        "diagnostic_complexity_score"
    ].to_numpy(
        dtype=float
    )

    weighted = (
        nearest
        *
        (
            1.0
            +
            COMPLEXITY_WEIGHT
            * complexity
        )
    )

    top_threshold = g[
        "diagnostic_complexity_score"
    ].quantile(
        1.0
        - TOP_COMPLEXITY_FRACTION
    )

    top_mask = (
        g[
            "diagnostic_complexity_score"
        ].to_numpy()
        >= top_threshold
    )

    boundary_mask = g[
        "support_boundary"
    ].astype(bool).to_numpy()

    sonic_mask = g[
        "near_sonic"
    ].astype(bool).to_numpy()

    low_alpha_mask = g[
        "low_alpha"
    ].astype(bool).to_numpy()

    def subset_stats(mask):

        x = nearest[mask]

        if len(x) == 0:
            return np.nan, np.nan

        return (
            float(
                np.quantile(
                    x,
                    0.95,
                )
            ),
            float(
                np.max(x)
            ),
        )

    top_p95, top_max = (
        subset_stats(
            top_mask
        )
    )

    boundary_p95, boundary_max = (
        subset_stats(
            boundary_mask
        )
    )

    sonic_p95, sonic_max = (
        subset_stats(
            sonic_mask
        )
    )

    low_p95, low_max = (
        subset_stats(
            low_alpha_mask
        )
    )

    anchors = selected_rows

    previous_budget = None

    budget_index = (
        BUDGETS.index(
            budget
        )
    )

    if budget_index > 0:
        previous_budget = (
            BUDGETS[
                budget_index - 1
            ]
        )

    return {
        "branch":
            branch,

        "budget":
            budget,

        "previous_budget":
            previous_budget,

        "geometry_mean":
            float(
                np.mean(nearest)
            ),

        "geometry_p95":
            float(
                np.quantile(
                    nearest,
                    0.95,
                )
            ),

        "geometry_max":
            float(
                np.max(nearest)
            ),

        "complexity_weighted_p95":
            float(
                np.quantile(
                    weighted,
                    0.95,
                )
            ),

        "complexity_weighted_max":
            float(
                np.max(weighted)
            ),

        "top5_complexity_p95":
            top_p95,

        "top5_complexity_max":
            top_max,

        "boundary_p95":
            boundary_p95,

        "boundary_max":
            boundary_max,

        "sonic_p95":
            sonic_p95,

        "sonic_max":
            sonic_max,

        "low_alpha_p95":
            low_p95,

        "low_alpha_max":
            low_max,

        "n_boundary_anchors":
            int(
                anchors[
                    "support_boundary"
                ].sum()
            ),

        "n_sonic_anchors":
            int(
                anchors[
                    "near_sonic"
                ].sum()
            ),

        "n_low_alpha_anchors":
            int(
                anchors[
                    "low_alpha"
                ].sum()
            ),

        "n_subsonic":
            int(
                (
                    anchors["Mach"]
                    < 1.0
                ).sum()
            ),

        "n_M_equal_1":
            int(
                np.isclose(
                    anchors["Mach"],
                    1.0,
                    atol=1e-12,
                    rtol=0.0,
                ).sum()
            ),

        "n_supersonic":
            int(
                (
                    anchors["Mach"]
                    > 1.0
                ).sum()
            ),
    }


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        INPUT
    )

    if len(df) != 9212:
        raise RuntimeError(
            f"Expected 9212 C12a nodes, "
            f"got {len(df)}."
        )

    required = {
        "branch",
        "global_index",
        "Mach",
        "alpha",
        "cr_final",
        "ci_final",
        "diagnostic_complexity_score",
        "modal_rel_l2_max",
        "spectral_grad_max",
        "curvature_max",
        "modal_rel_l2_max_rank",
        "spectral_grad_max_rank",
        "curvature_max_rank",
        "near_sonic",
        "low_alpha",
        "support_boundary",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise RuntimeError(
            "Missing C12a columns: "
            + ", ".join(
                sorted(missing)
            )
        )

    all_orders = []
    summaries = []
    geometry_info = {}

    for branch in [
        "A",
        "B",
    ]:

        g0 = df[
            df["branch"] == branch
        ].copy()

        (
            order,
            g,
            coords,
            geometry,
        ) = build_anchor_order(
            branch,
            g0,
        )

        all_orders.append(
            order
        )

        geometry_info[
            branch
        ] = geometry

        for budget in BUDGETS:

            summaries.append(
                coverage_metrics(
                    branch,
                    budget,
                    order,
                    g,
                    coords,
                )
            )

    orders = pd.concat(
        all_orders,
        ignore_index=True,
    )

    summary = pd.DataFrame(
        summaries
    )

    # ---------------------------------------------------------
    # Marginal improvements relative to previous budget
    # ---------------------------------------------------------

    summary[
        "geometry_max_improvement_pct"
    ] = np.nan

    summary[
        "weighted_max_improvement_pct"
    ] = np.nan

    for branch, idx in summary.groupby(
        "branch"
    ).groups.items():

        indices = list(idx)

        for k in range(
            1,
            len(indices),
        ):

            i0 = indices[k - 1]
            i1 = indices[k]

            old = summary.loc[
                i0,
                "geometry_max",
            ]

            new = summary.loc[
                i1,
                "geometry_max",
            ]

            summary.loc[
                i1,
                "geometry_max_improvement_pct",
            ] = (
                100.0
                * (old - new)
                / old
            )

            old = summary.loc[
                i0,
                "complexity_weighted_max",
            ]

            new = summary.loc[
                i1,
                "complexity_weighted_max",
            ]

            summary.loc[
                i1,
                "weighted_max_improvement_pct",
            ] = (
                100.0
                * (old - new)
                / old
            )

    # ---------------------------------------------------------
    # Nestedness checks
    # ---------------------------------------------------------

    failures = []

    for branch in [
        "A",
        "B",
    ]:

        o = orders[
            orders["branch"]
            == branch
        ]

        previous = set()

        for budget in BUDGETS:

            current = set(
                o.loc[
                    o["anchor_order"]
                    <= budget,
                    "global_index",
                ].astype(int)
            )

            if len(current) != budget:

                failures.append(
                    f"{branch}: budget {budget} "
                    f"contains {len(current)} anchors"
                )

            if not previous.issubset(
                current
            ):

                failures.append(
                    f"{branch}: nestedness failed "
                    f"at budget {budget}"
                )

            previous = current

    orders.to_csv(
        OUTDIR
        / "C12B_ANCHOR_ORDER.csv",
        index=False,
    )

    summary.to_csv(
        OUTDIR
        / "C12B_BUDGET_SUMMARY.csv",
        index=False,
    )

    config = {
        "budgets":
            BUDGETS,

        "complexity_weight":
            COMPLEXITY_WEIGHT,

        "boundary_boost":
            BOUNDARY_BOOST,

        "sonic_boost":
            SONIC_BOOST,

        "top_complexity_fraction":
            TOP_COMPLEXITY_FRACTION,

        "distance":
            (
                "Euclidean distance in branch-wise "
                "normalized (Mach, alpha)"
            ),

        "selection":
            (
                "mandatory geometric/sonic/complexity "
                "sentinels followed by weighted "
                "farthest-point sampling"
            ),

        "geometry":
            geometry_info,
    }

    (
        OUTDIR
        / "C12B_CONFIG.json"
    ).write_text(
        json.dumps(
            config,
            indent=2,
        )
        + "\n"
    )

    status = {
        "stage":
            "C12b_nested_anchor_design",

        "status":
            (
                "PASS"
                if not failures
                else "FAIL"
            ),

        "budgets":
            BUDGETS,

        "max_budget_per_branch":
            max(BUDGETS),

        "branch_A_candidates":
            3809,

        "branch_B_candidates":
            5403,

        "final_anchor_budget_selected":
            False,

        "nested_sets":
            not bool(
                failures
            ),

        "failures":
            failures,
    }

    (
        OUTDIR
        / "C12B_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print(
        "=" * 118
    )

    print(
        "C12b — NESTED ANCHOR DESIGN"
    )

    print(
        "=" * 118
    )

    print()

    cols = [
        "branch",
        "budget",
        "geometry_p95",
        "geometry_max",
        "complexity_weighted_p95",
        "complexity_weighted_max",
        "top5_complexity_max",
        "boundary_max",
        "sonic_max",
        "n_boundary_anchors",
        "n_sonic_anchors",
        "n_low_alpha_anchors",
        "n_subsonic",
        "n_M_equal_1",
        "n_supersonic",
        "geometry_max_improvement_pct",
        "weighted_max_improvement_pct",
    ]

    print(
        summary[
            cols
        ].to_string(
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


if __name__ == "__main__":
    main()
