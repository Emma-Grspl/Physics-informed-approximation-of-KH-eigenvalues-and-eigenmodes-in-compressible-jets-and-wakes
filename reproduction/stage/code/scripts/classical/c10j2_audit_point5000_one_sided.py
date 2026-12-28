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

HFILE = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_final_refinement/shards/"
    / "task_00.csv"
)

IFILE = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_center_refinement/shards/"
    / "task_00.csv"
)

OUTDIR = (
    ROOT
    / "results/classical/global_v1/"
    / "final_two_audit"
)

TARGET_INDEX = 5000


def as_bool(s):
    return (
        s.astype(str)
        .str.lower()
        .eq("true")
    )


def poly_prediction(
    frame,
    *,
    xcol,
    x0,
    degree,
    npoints,
):

    q = (
        frame
        .sort_values(
            xcol,
            ascending=False,
        )
        .head(npoints)
        .copy()
    )

    if len(q) < degree + 1:
        return None

    x = (
        q[xcol]
        .to_numpy(dtype=float)
        - x0
    )

    cr = q[
        "cr_best"
    ].to_numpy(
        dtype=float
    )

    ci = q[
        "ci_best"
    ].to_numpy(
        dtype=float
    )

    pcr = np.polyfit(
        x,
        cr,
        degree,
    )

    pci = np.polyfit(
        x,
        ci,
        degree,
    )

    pred_cr = float(
        np.polyval(
            pcr,
            0.0,
        )
    )

    pred_ci = float(
        np.polyval(
            pci,
            0.0,
        )
    )

    fit_cr = np.polyval(
        pcr,
        x,
    )

    fit_ci = np.polyval(
        pci,
        x,
    )

    rms = float(
        np.sqrt(
            np.mean(
                (fit_cr - cr) ** 2
                +
                (fit_ci - ci) ** 2
            )
        )
    )

    return {
        "degree":
            degree,

        "npoints":
            npoints,

        "pred_cr":
            pred_cr,

        "pred_ci":
            pred_ci,

        "fit_rms":
            rms,

        "x_min":
            float(
                q[xcol].min()
            ),

        "x_max":
            float(
                q[xcol].max()
            ),
    }


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    base = pd.read_csv(
        AUDIT
    )

    base = base[
        base["branch"].eq("B")
    ].copy()

    refined = pd.read_csv(
        REFINED
    )

    refined[
        "final_certified_bool"
    ] = as_bool(
        refined[
            "final_certified"
        ]
    )

    replacement = refined[
        refined[
            "final_certified_bool"
        ]
    ][
        [
            "global_index",
            "cr_refined",
            "ci_refined",
        ]
    ].copy()

    replacement = replacement.rename(
        columns={
            "cr_refined":
                "cr_C10f_certified",

            "ci_refined":
                "ci_C10f_certified",
        }
    )

    base = base.merge(
        replacement,
        on="global_index",
        how="left",
        validate="one_to_one",
    )

    base[
        "cr_best"
    ] = np.where(
        np.isfinite(
            base[
                "cr_C10f_certified"
            ]
        ),
        base[
            "cr_C10f_certified"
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
                "ci_C10f_certified"
            ]
        ),
        base[
            "ci_C10f_certified"
        ],
        base[
            "ci"
        ],
    )

    t = base[
        base[
            "global_index"
        ]
        == TARGET_INDEX
    ]

    if len(t) != 1:
        raise RuntimeError(
            "Target 5000 not found."
        )

    target = t.iloc[0]

    M0 = float(
        target["Mach"]
    )

    a0 = float(
        target["alpha"]
    )

    print(
        "=" * 110
    )

    print(
        "C10j2 — ONE-SIDED CONTINUATION AUDIT"
    )

    print(
        f"global_index={TARGET_INDEX}"
    )

    print(
        f"M={M0:.6f}, alpha={a0:.6f}"
    )

    print(
        "=" * 110
    )

    # ======================================================
    # ALPHA DIRECTION
    # ======================================================

    alpha_side = base[
        np.isclose(
            base["Mach"],
            M0,
            atol=1e-12,
            rtol=0.0,
        )
        &
        (
            base["alpha"]
            < a0
        )
    ].copy()

    alpha_side = (
        alpha_side
        .sort_values(
            "alpha",
            ascending=False,
        )
    )

    print()
    print(
        "NEAREST POINTS ALONG ALPHA "
        "(same Mach, one-sided)"
    )

    print(
        alpha_side[
            [
                "global_index",
                "Mach",
                "alpha",
                "cr_best",
                "ci_best",
                "source_family",
            ]
        ]
        .head(10)
        .to_string(
            index=False
        )
    )

    predictions = []

    # Several fits:
    # linear = robust local slope,
    # quadratic = local curvature,
    # different windows = sensitivity audit.
    for degree, npoints in [
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 6),
        (2, 3),
        (2, 4),
        (2, 6),
        (2, 8),
        (3, 4),
        (3, 6),
        (3, 8),
    ]:

        pred = poly_prediction(
            alpha_side,
            xcol="alpha",
            x0=a0,
            degree=degree,
            npoints=npoints,
        )

        if pred is None:
            continue

        pred[
            "direction"
        ] = "alpha"

        predictions.append(
            pred
        )

    # ======================================================
    # MACH DIRECTION
    # ======================================================

    M_side = base[
        np.isclose(
            base["alpha"],
            a0,
            atol=1e-12,
            rtol=0.0,
        )
        &
        (
            base["Mach"]
            < M0
        )
    ].copy()

    M_side = (
        M_side
        .sort_values(
            "Mach",
            ascending=False,
        )
    )

    print()
    print(
        "NEAREST POINTS ALONG MACH "
        "(same alpha, one-sided)"
    )

    print(
        M_side[
            [
                "global_index",
                "Mach",
                "alpha",
                "cr_best",
                "ci_best",
                "source_family",
            ]
        ]
        .head(10)
        .to_string(
            index=False
        )
    )

    for degree, npoints in [
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 3),
        (2, 4),
    ]:

        pred = poly_prediction(
            M_side,
            xcol="Mach",
            x0=M0,
            degree=degree,
            npoints=npoints,
        )

        if pred is None:
            continue

        pred[
            "direction"
        ] = "Mach"

        predictions.append(
            pred
        )

    pred_df = pd.DataFrame(
        predictions
    )

    pred_df = pred_df[
        [
            "direction",
            "degree",
            "npoints",
            "pred_cr",
            "pred_ci",
            "fit_rms",
            "x_min",
            "x_max",
        ]
    ]

    print()
    print(
        "=" * 110
    )

    print(
        "ONE-SIDED PREDICTIONS"
    )

    print(
        "=" * 110
    )

    print(
        pred_df.to_string(
            index=False
        )
    )

    pred_df.to_csv(
        OUTDIR
        / "C10j2_point5000_predictions.csv",
        index=False,
    )

    # ======================================================
    # Robust consensus of local extrapolations
    # ======================================================

    # Prefer fits that are both local and simple.
    preferred = pred_df[
        (
            (
                pred_df[
                    "direction"
                ]
                == "alpha"
            )
            &
            (
                pred_df[
                    "degree"
                ]
                <= 2
            )
            &
            (
                pred_df[
                    "npoints"
                ]
                <= 6
            )
        )
        |
        (
            (
                pred_df[
                    "direction"
                ]
                == "Mach"
            )
            &
            (
                pred_df[
                    "degree"
                ]
                == 1
            )
        )
    ].copy()

    consensus_cr = float(
        preferred[
            "pred_cr"
        ].median()
    )

    consensus_ci = float(
        preferred[
            "pred_ci"
        ].median()
    )

    spread = np.abs(
        (
            preferred[
                "pred_cr"
            ].to_numpy(
                dtype=float
            )
            +
            1j
            * preferred[
                "pred_ci"
            ].to_numpy(
                dtype=float
            )
        )
        -
        complex(
            consensus_cr,
            consensus_ci,
        )
    )

    consensus_spread = float(
        np.median(
            spread
        )
    )

    print()
    print(
        "=" * 110
    )

    print(
        "ROBUST ONE-SIDED CONSENSUS"
    )

    print(
        "=" * 110
    )

    print(
        "cr =",
        f"{consensus_cr:.12e}",
    )

    print(
        "ci =",
        f"{consensus_ci:.12e}",
    )

    print(
        "median complex spread =",
        f"{consensus_spread:.12e}",
    )

    # ======================================================
    # Candidates
    # ======================================================

    c10f = refined[
        refined[
            "global_index"
        ]
        == TARGET_INDEX
    ].iloc[0]

    h = pd.read_csv(
        HFILE
    ).iloc[0]

    i = pd.read_csv(
        IFILE
    ).iloc[0]

    candidates = pd.DataFrame(
        [
            {
                "candidate": "C9",
                "cr": float(
                    target["cr"]
                ),
                "ci": float(
                    target["ci"]
                ),
            },
            {
                "candidate": "C10f",
                "cr": float(
                    c10f[
                        "cr_refined"
                    ]
                ),
                "ci": float(
                    c10f[
                        "ci_refined"
                    ]
                ),
            },
            {
                "candidate": "C10h",
                "cr": float(
                    h[
                        "cr_refined"
                    ]
                ),
                "ci": float(
                    h[
                        "ci_refined"
                    ]
                ),
            },
            {
                "candidate": "C10i",
                "cr": float(
                    i[
                        "cr_refined"
                    ]
                ),
                "ci": float(
                    i[
                        "ci_refined"
                    ]
                ),
            },
        ]
    )

    candidates[
        "omega_i"
    ] = (
        a0
        * candidates[
            "ci"
        ]
    )

    consensus = complex(
        consensus_cr,
        consensus_ci,
    )

    candidates[
        "delta_to_consensus"
    ] = [
        abs(
            complex(
                row.cr,
                row.ci,
            )
            - consensus
        )
        for row in (
            candidates.itertuples()
        )
    ]

    # Also compute mean distance to every preferred
    # extrapolation, not only their median.
    preferred_z = (
        preferred[
            "pred_cr"
        ].to_numpy(
            dtype=float
        )
        +
        1j
        * preferred[
            "pred_ci"
        ].to_numpy(
            dtype=float
        )
    )

    candidates[
        "mean_delta_to_predictions"
    ] = [
        float(
            np.mean(
                np.abs(
                    preferred_z
                    - complex(
                        row.cr,
                        row.ci,
                    )
                )
            )
        )
        for row in (
            candidates.itertuples()
        )
    ]

    candidates = (
        candidates
        .sort_values(
            [
                "mean_delta_to_predictions",
                "delta_to_consensus",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    candidates[
        "rank"
    ] = (
        np.arange(
            len(candidates)
        )
        + 1
    )

    print()
    print(
        "=" * 110
    )

    print(
        "FINAL CANDIDATE RANKING FOR 5000"
    )

    print(
        "=" * 110
    )

    print(
        candidates.to_string(
            index=False
        )
    )

    candidates.to_csv(
        OUTDIR
        / "C10j2_point5000_candidate_ranking.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
