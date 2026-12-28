#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

AUDIT = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_audit/analysis/"
    / "C10e_spectral_audit_full.csv"
)

REFINED = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_refinement/analysis/"
    / "C10f_refinement_full.csv"
)

H_DIR = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_final_refinement/shards"
)

I_DIR = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_center_refinement/shards"
)

OUTDIR = (
    ROOT
    / "results/classical/global_v1/"
    / "final_two_audit"
)

TARGETS = [
    5000,
    8563,
]


def interpolate_complex(
    x0,
    x1,
    z1,
    x2,
    z2,
):

    if np.isclose(
        x1,
        x2,
    ):
        return None

    w = (
        (x0 - x1)
        / (x2 - x1)
    )

    return (
        z1
        + w * (z2 - z1)
    )


def axis_prediction(
    df,
    *,
    target,
    axis,
):

    if axis == "alpha":

        fixed = "Mach"
        xcol = "alpha"

    elif axis == "Mach":

        fixed = "alpha"
        xcol = "Mach"

    else:
        raise ValueError(axis)

    x0 = float(
        target[xcol]
    )

    fixed0 = float(
        target[fixed]
    )

    q = df[
        np.isclose(
            df[fixed],
            fixed0,
            atol=1e-12,
            rtol=0.0,
        )
        &
        (
            df["global_index"]
            != int(
                target[
                    "global_index"
                ]
            )
        )
    ].copy()

    below = q[
        q[xcol] < x0
    ].sort_values(
        xcol,
        ascending=False,
    )

    above = q[
        q[xcol] > x0
    ].sort_values(
        xcol,
        ascending=True,
    )

    if (
        below.empty
        or above.empty
    ):
        return None

    lo = below.iloc[0]
    hi = above.iloc[0]

    zlo = complex(
        float(
            lo["cr_best"]
        ),
        float(
            lo["ci_best"]
        ),
    )

    zhi = complex(
        float(
            hi["cr_best"]
        ),
        float(
            hi["ci_best"]
        ),
    )

    zpred = interpolate_complex(
        x0,
        float(
            lo[xcol]
        ),
        zlo,
        float(
            hi[xcol]
        ),
        zhi,
    )

    return {
        "axis":
            axis,

        "lower_global_index":
            int(
                lo[
                    "global_index"
                ]
            ),

        "upper_global_index":
            int(
                hi[
                    "global_index"
                ]
            ),

        "lower_x":
            float(
                lo[xcol]
            ),

        "upper_x":
            float(
                hi[xcol]
            ),

        "lower_cr":
            zlo.real,

        "lower_ci":
            zlo.imag,

        "upper_cr":
            zhi.real,

        "upper_ci":
            zhi.imag,

        "pred_cr":
            zpred.real,

        "pred_ci":
            zpred.imag,
    }


def local_plane_prediction(
    df,
    target,
    n=20,
):

    q = df[
        df[
            "global_index"
        ]
        != int(
            target[
                "global_index"
            ]
        )
    ].copy()

    M0 = float(
        target["Mach"]
    )

    a0 = float(
        target["alpha"]
    )

    dM_all = np.abs(
        q["Mach"].to_numpy(
            dtype=float
        )
        - M0
    )

    da_all = np.abs(
        q["alpha"].to_numpy(
            dtype=float
        )
        - a0
    )

    positive_M = dM_all[
        dM_all > 1e-14
    ]

    positive_a = da_all[
        da_all > 1e-14
    ]

    scale_M = (
        float(
            positive_M.min()
        )
        if len(
            positive_M
        )
        else 1.0
    )

    scale_a = (
        float(
            positive_a.min()
        )
        if len(
            positive_a
        )
        else 1.0
    )

    q[
        "local_distance"
    ] = np.sqrt(
        (
            (
                q["Mach"]
                - M0
            )
            / scale_M
        ) ** 2
        +
        (
            (
                q["alpha"]
                - a0
            )
            / scale_a
        ) ** 2
    )

    local = (
        q.sort_values(
            "local_distance"
        )
        .head(n)
        .copy()
    )

    dM = (
        local["Mach"]
        .to_numpy(
            dtype=float
        )
        - M0
    )

    da = (
        local["alpha"]
        .to_numpy(
            dtype=float
        )
        - a0
    )

    X = np.column_stack(
        [
            np.ones(
                len(local)
            ),
            dM,
            da,
        ]
    )

    ycr = local[
        "cr_best"
    ].to_numpy(
        dtype=float
    )

    yci = local[
        "ci_best"
    ].to_numpy(
        dtype=float
    )

    beta_cr = np.linalg.lstsq(
        X,
        ycr,
        rcond=None,
    )[0]

    beta_ci = np.linalg.lstsq(
        X,
        yci,
        rcond=None,
    )[0]

    pred_cr = float(
        beta_cr[0]
    )

    pred_ci = float(
        beta_ci[0]
    )

    fit_cr = (
        X @ beta_cr
    )

    fit_ci = (
        X @ beta_ci
    )

    rms = float(
        np.sqrt(
            np.mean(
                (
                    fit_cr
                    - ycr
                ) ** 2
                +
                (
                    fit_ci
                    - yci
                ) ** 2
            )
        )
    )

    return (
        {
            "pred_cr":
                pred_cr,

            "pred_ci":
                pred_ci,

            "fit_rms_complex":
                rms,

            "scale_M":
                scale_M,

            "scale_alpha":
                scale_a,

            "n_neighbors":
                len(local),
        },
        local,
    )


def load_optional(
    path,
):

    if path.exists():
        return pd.read_csv(
            path
        )

    return pd.DataFrame()


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    base = pd.read_csv(
        AUDIT
    )

    base = base[
        base["branch"] == "B"
    ].copy()

    ref = pd.read_csv(
        REFINED
    )

    # Current best spectrum:
    # C9 everywhere, replaced by C10f candidate
    # whenever C10f produced a finite correction.
    ref_small = ref[
        [
            "global_index",
            "cr_refined",
            "ci_refined",
        ]
    ].copy()

    ref_small = ref_small.rename(
        columns={
            "cr_refined":
                "cr_C10f",

            "ci_refined":
                "ci_C10f",
        }
    )

    base = base.merge(
        ref_small,
        on="global_index",
        how="left",
        validate="one_to_one",
    )

    base[
        "cr_best"
    ] = np.where(
        np.isfinite(
            base[
                "cr_C10f"
            ]
        ),
        base[
            "cr_C10f"
        ],
        base[
            "cr"
        ],
    )

    base[
        "ci_best"
    ] = np.where(
        np.isfinite(
            base[
                "ci_C10f"
            ]
        ),
        base[
            "ci_C10f"
        ],
        base[
            "ci"
        ],
    )

    all_comparisons = []
    all_neighbors = []

    for target_index in TARGETS:

        t = base[
            base[
                "global_index"
            ]
            == target_index
        ]

        if len(t) != 1:

            raise RuntimeError(
                f"Cannot locate target "
                f"{target_index}."
            )

        target = t.iloc[0]

        M0 = float(
            target["Mach"]
        )

        a0 = float(
            target["alpha"]
        )

        print()
        print(
            "=" * 120
        )

        print(
            f"TARGET {target_index}"
        )

        print(
            f"M={M0:.6f} "
            f"alpha={a0:.6f}"
        )

        print(
            "=" * 120
        )

        # --------------------------------------------------
        # Immediate neighbours at fixed M
        # --------------------------------------------------

        same_M = base[
            np.isclose(
                base["Mach"],
                M0,
                atol=1e-12,
                rtol=0.0,
            )
            &
            (
                base[
                    "global_index"
                ]
                != target_index
            )
        ].copy()

        same_M[
            "distance"
        ] = np.abs(
            same_M["alpha"]
            - a0
        )

        same_M = (
            same_M
            .sort_values(
                "distance"
            )
            .head(8)
        )

        same_M[
            "target_global_index"
        ] = target_index

        same_M[
            "neighbor_type"
        ] = "same_M"

        all_neighbors.append(
            same_M
        )

        # --------------------------------------------------
        # Immediate neighbours at fixed alpha
        # --------------------------------------------------

        same_a = base[
            np.isclose(
                base["alpha"],
                a0,
                atol=1e-12,
                rtol=0.0,
            )
            &
            (
                base[
                    "global_index"
                ]
                != target_index
            )
        ].copy()

        same_a[
            "distance"
        ] = np.abs(
            same_a["Mach"]
            - M0
        )

        same_a = (
            same_a
            .sort_values(
                "distance"
            )
            .head(8)
        )

        same_a[
            "target_global_index"
        ] = target_index

        same_a[
            "neighbor_type"
        ] = "same_alpha"

        all_neighbors.append(
            same_a
        )

        print()
        print(
            "NEAREST AT FIXED M"
        )

        cols = [
            "global_index",
            "Mach",
            "alpha",
            "cr_best",
            "ci_best",
            "source_family",
        ]

        print(
            same_M[
                cols
            ].to_string(
                index=False
            )
        )

        print()
        print(
            "NEAREST AT FIXED ALPHA"
        )

        print(
            same_a[
                cols
            ].to_string(
                index=False
            )
        )

        # --------------------------------------------------
        # Interpolations
        # --------------------------------------------------

        pred_alpha = (
            axis_prediction(
                base,
                target=target,
                axis="alpha",
            )
        )

        pred_M = (
            axis_prediction(
                base,
                target=target,
                axis="Mach",
            )
        )

        pred_plane, plane_neighbors = (
            local_plane_prediction(
                base,
                target,
                n=20,
            )
        )

        plane_neighbors[
            "target_global_index"
        ] = target_index

        plane_neighbors[
            "neighbor_type"
        ] = "local_plane"

        all_neighbors.append(
            plane_neighbors
        )

        print()
        print(
            "LOCAL PREDICTIONS"
        )

        if pred_alpha:

            print(
                "alpha interpolation : "
                f"cr={pred_alpha['pred_cr']:.12e} "
                f"ci={pred_alpha['pred_ci']:.12e}"
            )

        if pred_M:

            print(
                "Mach interpolation  : "
                f"cr={pred_M['pred_cr']:.12e} "
                f"ci={pred_M['pred_ci']:.12e}"
            )

        print(
            "2D local plane       : "
            f"cr={pred_plane['pred_cr']:.12e} "
            f"ci={pred_plane['pred_ci']:.12e} "
            f"(fit RMS={pred_plane['fit_rms_complex']:.3e})"
        )

        # --------------------------------------------------
        # Candidate values
        # --------------------------------------------------

        candidates = []

        candidates.append(
            (
                "C9",
                float(
                    target["cr"]
                ),
                float(
                    target["ci"]
                ),
            )
        )

        if np.isfinite(
            target[
                "cr_C10f"
            ]
        ):

            candidates.append(
                (
                    "C10f",
                    float(
                        target[
                            "cr_C10f"
                        ]
                    ),
                    float(
                        target[
                            "ci_C10f"
                        ]
                    ),
                )
            )

        # Map target index -> corresponding task.
        task = (
            0
            if target_index == 5000
            else 1
        )

        h = load_optional(
            H_DIR
            / f"task_{task:02d}.csv"
        )

        if not h.empty:

            candidates.append(
                (
                    "C10h",
                    float(
                        h.iloc[0][
                            "cr_refined"
                        ]
                    ),
                    float(
                        h.iloc[0][
                            "ci_refined"
                        ]
                    ),
                )
            )

        i = load_optional(
            I_DIR
            / f"task_{task:02d}.csv"
        )

        if not i.empty:

            candidates.append(
                (
                    "C10i",
                    float(
                        i.iloc[0][
                            "cr_refined"
                        ]
                    ),
                    float(
                        i.iloc[0][
                            "ci_refined"
                        ]
                    ),
                )
            )

        print()
        print(
            "CANDIDATE COMPARISON"
        )

        rows = []

        for (
            name,
            cr,
            ci,
        ) in candidates:

            z = complex(
                cr,
                ci,
            )

            row = {
                "global_index":
                    target_index,

                "Mach":
                    M0,

                "alpha":
                    a0,

                "candidate":
                    name,

                "cr":
                    cr,

                "ci":
                    ci,

                "omega_i":
                    a0 * ci,
            }

            if pred_alpha:

                za = complex(
                    pred_alpha[
                        "pred_cr"
                    ],
                    pred_alpha[
                        "pred_ci"
                    ],
                )

                row[
                    "delta_to_alpha_interp"
                ] = abs(
                    z - za
                )

            else:

                row[
                    "delta_to_alpha_interp"
                ] = np.nan

            if pred_M:

                zm = complex(
                    pred_M[
                        "pred_cr"
                    ],
                    pred_M[
                        "pred_ci"
                    ],
                )

                row[
                    "delta_to_M_interp"
                ] = abs(
                    z - zm
                )

            else:

                row[
                    "delta_to_M_interp"
                ] = np.nan

            zp = complex(
                pred_plane[
                    "pred_cr"
                ],
                pred_plane[
                    "pred_ci"
                ],
            )

            row[
                "delta_to_2D_plane"
            ] = abs(
                z - zp
            )

            rows.append(
                row
            )

        comp = pd.DataFrame(
            rows
        )

        all_comparisons.append(
            comp
        )

        print(
            comp.to_string(
                index=False
            )
        )

    comparisons = pd.concat(
        all_comparisons,
        ignore_index=True,
    )

    neighbors = pd.concat(
        all_neighbors,
        ignore_index=True,
    )

    comparisons.to_csv(
        OUTDIR
        / "C10j_candidate_comparison.csv",
        index=False,
    )

    neighbors.to_csv(
        OUTDIR
        / "C10j_local_neighbors.csv",
        index=False,
    )

    # Rank candidate versions separately for each point.
    rank_rows = []

    for idx in TARGETS:

        q = comparisons[
            comparisons[
                "global_index"
            ]
            == idx
        ].copy()

        metrics = [
            "delta_to_alpha_interp",
            "delta_to_M_interp",
            "delta_to_2D_plane",
        ]

        for metric in metrics:

            q[
                f"rank_{metric}"
            ] = (
                q[metric]
                .rank(
                    method="min"
                )
            )

        q[
            "mean_rank"
        ] = q[
            [
                f"rank_{m}"
                for m in metrics
            ]
        ].mean(
            axis=1
        )

        rank_rows.append(
            q.sort_values(
                "mean_rank"
            )
        )

    ranking = pd.concat(
        rank_rows,
        ignore_index=True,
    )

    ranking.to_csv(
        OUTDIR
        / "C10j_candidate_ranking.csv",
        index=False,
    )

    print()
    print(
        "=" * 120
    )

    print(
        "FINAL LOCAL-CONTINUITY RANKING"
    )

    print(
        "=" * 120
    )

    print(
        ranking[
            [
                "global_index",
                "candidate",
                "cr",
                "ci",
                "delta_to_alpha_interp",
                "delta_to_M_interp",
                "delta_to_2D_plane",
                "mean_rank",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "Wrote:"
    )

    print(
        OUTDIR
        / "C10j_candidate_comparison.csv"
    )

    print(
        OUTDIR
        / "C10j_candidate_ranking.csv"
    )

    print(
        OUTDIR
        / "C10j_local_neighbors.csv"
    )


if __name__ == "__main__":
    main()
