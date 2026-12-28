#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SPECTRUM = (
    ROOT
    / "classical_ref/spectral/C11/"
    / "reference_jet_all_full.csv"
)

PAIRS = (
    ROOT
    / "classical_ref/modal/C11/"
    / "audit/C11G_LOCAL_CONTINUITY_PAIRS.csv"
)

OUTDIR = (
    ROOT
    / "results/learning/anchor_design/C12a"
)


def percentile_rank(s):
    return pd.Series(
        s,
        dtype=float,
    ).rank(
        method="average",
        pct=True,
    )


def add_curvature(
    df,
    group_cols,
    coordinate,
    output_column,
):

    out = np.zeros(
        len(df),
        dtype=float,
    )

    for _, indices in df.groupby(
        group_cols,
        sort=False,
    ).groups.items():

        g = (
            df.loc[list(indices)]
            .sort_values(coordinate)
        )

        if len(g) < 3:
            continue

        ids = g.index.to_numpy()

        x = g[
            coordinate
        ].to_numpy(dtype=float)

        c = (
            g["cr_final"].to_numpy(dtype=float)
            +
            1j
            * g["ci_final"].to_numpy(dtype=float)
        )

        for k in range(
            1,
            len(g) - 1,
        ):

            h1 = x[k] - x[k - 1]
            h2 = x[k + 1] - x[k]

            if h1 <= 0.0 or h2 <= 0.0:
                continue

            slope_left = (
                c[k] - c[k - 1]
            ) / h1

            slope_right = (
                c[k + 1] - c[k]
            ) / h2

            out[
                ids[k]
            ] = (
                abs(
                    slope_right
                    - slope_left
                )
                /
                (
                    0.5
                    * (h1 + h2)
                )
            )

    df[
        output_column
    ] = out


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    spec = pd.read_csv(
        SPECTRUM
    ).reset_index(
        drop=True
    )

    pairs = pd.read_csv(
        PAIRS
    )

    if len(spec) != 9212:
        raise RuntimeError(
            f"Expected 9212 spectrum rows, "
            f"got {len(spec)}."
        )

    if len(pairs) != 17795:
        raise RuntimeError(
            f"Expected 17795 local pairs, "
            f"got {len(pairs)}."
        )

    if spec[
        "global_index"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate global_index."
        )

    gid_to_row = {
        int(gid): i
        for i, gid in enumerate(
            spec["global_index"]
        )
    }

    n = len(spec)

    modal_max = np.zeros(n)
    modal_sum = np.zeros(n)
    degree = np.zeros(
        n,
        dtype=int,
    )

    spectral_grad_max = np.zeros(n)
    cr_grad_max = np.zeros(n)
    ci_grad_max = np.zeros(n)

    # ---------------------------------------------------------
    # Edge-based local complexity
    # ---------------------------------------------------------

    for row in pairs.itertuples(
        index=False
    ):

        gid1 = int(
            row.global_index_1
        )

        gid2 = int(
            row.global_index_2
        )

        i = gid_to_row[gid1]
        j = gid_to_row[gid2]

        delta = float(
            row.delta_parameter
        )

        if delta <= 0.0:
            raise RuntimeError(
                "Non-positive parameter spacing."
            )

        modal_delta = float(
            row.aligned_pressure_rel_l2
        )

        cr1 = float(
            spec.loc[i, "cr_final"]
        )
        cr2 = float(
            spec.loc[j, "cr_final"]
        )

        ci1 = float(
            spec.loc[i, "ci_final"]
        )
        ci2 = float(
            spec.loc[j, "ci_final"]
        )

        dcr = abs(
            cr2 - cr1
        )

        dci = abs(
            ci2 - ci1
        )

        dc = np.hypot(
            dcr,
            dci,
        )

        cr_grad = dcr / delta
        ci_grad = dci / delta
        spectral_grad = dc / delta

        for q in [i, j]:

            modal_max[q] = max(
                modal_max[q],
                modal_delta,
            )

            modal_sum[q] += (
                modal_delta
            )

            degree[q] += 1

            spectral_grad_max[q] = max(
                spectral_grad_max[q],
                spectral_grad,
            )

            cr_grad_max[q] = max(
                cr_grad_max[q],
                cr_grad,
            )

            ci_grad_max[q] = max(
                ci_grad_max[q],
                ci_grad,
            )

    spec[
        "incident_degree"
    ] = degree

    spec[
        "modal_rel_l2_max"
    ] = modal_max

    spec[
        "modal_rel_l2_mean"
    ] = np.divide(
        modal_sum,
        degree,
        out=np.zeros_like(
            modal_sum
        ),
        where=degree > 0,
    )

    spec[
        "spectral_grad_max"
    ] = spectral_grad_max

    spec[
        "cr_grad_max"
    ] = cr_grad_max

    spec[
        "ci_grad_max"
    ] = ci_grad_max

    # ---------------------------------------------------------
    # Spectral curvature
    # ---------------------------------------------------------

    add_curvature(
        spec,
        [
            "branch",
            "Mach",
        ],
        "alpha",
        "curvature_alpha",
    )

    add_curvature(
        spec,
        [
            "branch",
            "alpha",
        ],
        "Mach",
        "curvature_Mach",
    )

    spec[
        "curvature_max"
    ] = spec[
        [
            "curvature_alpha",
            "curvature_Mach",
        ]
    ].max(
        axis=1
    )

    # ---------------------------------------------------------
    # Geometrical flags
    # ---------------------------------------------------------

    spec[
        "sonic_distance"
    ] = abs(
        spec["Mach"]
        - 1.0
    )

    spec[
        "near_sonic"
    ] = (
        spec[
            "sonic_distance"
        ]
        <= 0.0500000001
    )

    spec[
        "low_alpha"
    ] = (
        spec["alpha"]
        <= 0.1000000001
    )

    spec[
        "support_boundary"
    ] = False

    # alpha-support boundaries
    for _, idx in spec.groupby(
        [
            "branch",
            "Mach",
        ],
        sort=False,
    ).groups.items():

        g = spec.loc[
            list(idx)
        ]

        spec.loc[
            g["alpha"].idxmin(),
            "support_boundary",
        ] = True

        spec.loc[
            g["alpha"].idxmax(),
            "support_boundary",
        ] = True

    # Mach-support boundaries
    for _, idx in spec.groupby(
        [
            "branch",
            "alpha",
        ],
        sort=False,
    ).groups.items():

        g = spec.loc[
            list(idx)
        ]

        spec.loc[
            g["Mach"].idxmin(),
            "support_boundary",
        ] = True

        spec.loc[
            g["Mach"].idxmax(),
            "support_boundary",
        ] = True

    # ---------------------------------------------------------
    # Branch-normalized ranks
    # ---------------------------------------------------------

    rank_columns = [
        "modal_rel_l2_max",
        "modal_rel_l2_mean",
        "spectral_grad_max",
        "cr_grad_max",
        "ci_grad_max",
        "curvature_max",
    ]

    for col in rank_columns:

        spec[
            col + "_rank"
        ] = (
            spec
            .groupby("branch")[col]
            .transform(
                percentile_rank
            )
        )

    # Diagnostic only:
    # no anchor selection yet.
    spec[
        "diagnostic_complexity_score"
    ] = spec[
        [
            "modal_rel_l2_max_rank",
            "spectral_grad_max_rank",
            "curvature_max_rank",
        ]
    ].mean(
        axis=1
    )

    # ---------------------------------------------------------
    # Branch summaries
    # ---------------------------------------------------------

    summary_rows = []

    for branch, g in spec.groupby(
        "branch"
    ):

        summary_rows.append(
            {
                "branch":
                    branch,

                "n_points":
                    int(len(g)),

                "M_min":
                    float(
                        g["Mach"].min()
                    ),

                "M_max":
                    float(
                        g["Mach"].max()
                    ),

                "alpha_min":
                    float(
                        g["alpha"].min()
                    ),

                "alpha_max":
                    float(
                        g["alpha"].max()
                    ),

                "modal_max_p50":
                    float(
                        g[
                            "modal_rel_l2_max"
                        ].quantile(0.50)
                    ),

                "modal_max_p90":
                    float(
                        g[
                            "modal_rel_l2_max"
                        ].quantile(0.90)
                    ),

                "modal_max_p95":
                    float(
                        g[
                            "modal_rel_l2_max"
                        ].quantile(0.95)
                    ),

                "modal_max_p99":
                    float(
                        g[
                            "modal_rel_l2_max"
                        ].quantile(0.99)
                    ),

                "modal_max_max":
                    float(
                        g[
                            "modal_rel_l2_max"
                        ].max()
                    ),

                "spectral_grad_p95":
                    float(
                        g[
                            "spectral_grad_max"
                        ].quantile(0.95)
                    ),

                "spectral_grad_p99":
                    float(
                        g[
                            "spectral_grad_max"
                        ].quantile(0.99)
                    ),

                "spectral_grad_max":
                    float(
                        g[
                            "spectral_grad_max"
                        ].max()
                    ),

                "curvature_p95":
                    float(
                        g[
                            "curvature_max"
                        ].quantile(0.95)
                    ),

                "curvature_p99":
                    float(
                        g[
                            "curvature_max"
                        ].quantile(0.99)
                    ),

                "curvature_max":
                    float(
                        g[
                            "curvature_max"
                        ].max()
                    ),

                "n_near_sonic":
                    int(
                        g[
                            "near_sonic"
                        ].sum()
                    ),

                "n_low_alpha":
                    int(
                        g[
                            "low_alpha"
                        ].sum()
                    ),

                "n_support_boundary":
                    int(
                        g[
                            "support_boundary"
                        ].sum()
                    ),
            }
        )

    summary = pd.DataFrame(
        summary_rows
    )

    top = (
        spec
        .sort_values(
            [
                "branch",
                "diagnostic_complexity_score",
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
        .head(50)
    )

    # ---------------------------------------------------------
    # Write outputs
    # ---------------------------------------------------------

    spec.to_csv(
        OUTDIR
        / "C12A_NODE_COMPLEXITY.csv",
        index=False,
    )

    summary.to_csv(
        OUTDIR
        / "C12A_BRANCH_SUMMARY.csv",
        index=False,
    )

    top.to_csv(
        OUTDIR
        / "C12A_TOP_COMPLEXITY_POINTS.csv",
        index=False,
    )

    status = {
        "stage":
            "C12a_anchor_complexity_audit",

        "status":
            "PASS",

        "n_points":
            int(len(spec)),

        "branch_A":
            int(
                (
                    spec["branch"]
                    == "A"
                ).sum()
            ),

        "branch_B":
            int(
                (
                    spec["branch"]
                    == "B"
                ).sum()
            ),

        "n_continuity_edges":
            int(len(pairs)),

        "final_anchor_budget_selected":
            False,
    }

    (
        OUTDIR
        / "C12A_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print(
        "=" * 100
    )

    print(
        "C12a — ANCHOR COMPLEXITY AUDIT"
    )

    print(
        "=" * 100
    )

    print()

    print(
        summary.to_string(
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
