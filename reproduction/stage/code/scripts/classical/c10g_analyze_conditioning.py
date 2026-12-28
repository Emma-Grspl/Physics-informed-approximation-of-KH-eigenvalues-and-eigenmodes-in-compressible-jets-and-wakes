#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SHARDS = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "spectral_conditioning"
    / "shards"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "spectral_conditioning"
    / "analysis"
)

N_POINTS = 130

SETTINGS = [
    "L15_y1_h04",
    "L15_y1_h02",
    "L15_y1_h01",
    "L15_y1_h005",
    "L15_y15_h01",
    "L15_y05_h01",
    "L40_y15_h01",
    "L40_y1_h01",
    "L40_y05_h01",
]

EXPECTED_ROWS = (
    N_POINTS
    * len(SETTINGS)
)

CERT = 1e-8
STRICT = 1e-10

BASELINE = "L15_y1_h04"


def as_bool(s):

    return (
        s.astype(str)
        .str.lower()
        .eq("true")
    )


def main():

    files = sorted(
        SHARDS.glob(
            "chunk_*.csv"
        )
    )

    print(
        "Shards:",
        len(files),
    )

    df = pd.concat(
        [
            pd.read_csv(p)
            for p in files
        ],
        ignore_index=True,
    )

    print(
        "Rows:",
        len(df),
        "/",
        EXPECTED_ROWS,
    )

    if len(df) != EXPECTED_ROWS:

        raise RuntimeError(
            "Incomplete C10g table."
        )

    df["success"] = as_bool(
        df["success"]
    )

    df["residual_norm"] = (
        pd.to_numeric(
            df[
                "residual_norm"
            ],
            errors="coerce",
        )
    )

    df["cert_1e8"] = (
        df["success"]
        &
        np.isfinite(
            df[
                "residual_norm"
            ]
        )
        &
        (
            df[
                "residual_norm"
            ]
            <= CERT
        )
    )

    df["strict_1e10"] = (
        df["cert_1e8"]
        &
        (
            df[
                "residual_norm"
            ]
            <= STRICT
        )
    )

    baseline = (
        df[
            df[
                "setting"
            ]
            == BASELINE
        ][
            [
                "global_index",
                "residual_norm",
            ]
        ]
        .rename(
            columns={
                "residual_norm":
                    "baseline_residual"
            }
        )
    )

    df = df.merge(
        baseline,
        on="global_index",
        how="left",
        validate="many_to_one",
    )

    df[
        "improvement_factor"
    ] = (
        df[
            "baseline_residual"
        ]
        /
        df[
            "residual_norm"
        ]
    )

    summaries = []

    for name in SETTINGS:

        q = df[
            df[
                "setting"
            ]
            == name
        ]

        r = q[
            "residual_norm"
        ]

        summaries.append(
            {
                "setting":
                    name,

                "extent":
                    q[
                        "extent"
                    ].iloc[0],

                "matching_y":
                    q[
                        "matching_y"
                    ].iloc[0],

                "max_step":
                    q[
                        "max_step"
                    ].iloc[0],

                "n_success":
                    int(
                        q[
                            "success"
                        ].sum()
                    ),

                "n_le_1e8":
                    int(
                        q[
                            "cert_1e8"
                        ].sum()
                    ),

                "n_le_1e10":
                    int(
                        q[
                            "strict_1e10"
                        ].sum()
                    ),

                "median_residual":
                    float(
                        r.median()
                    ),

                "p95_residual":
                    float(
                        r.quantile(
                            0.95
                        )
                    ),

                "max_residual":
                    float(
                        r.max()
                    ),

                "median_improvement":
                    float(
                        q[
                            "improvement_factor"
                        ].median()
                    ),

                "max_total_nfev":
                    int(
                        (
                            q[
                                "left_nfev"
                            ]
                            +
                            q[
                                "right_nfev"
                            ]
                        ).max()
                    ),
            }
        )

    summary = pd.DataFrame(
        summaries
    )

    summary = summary.sort_values(
        [
            "n_le_1e8",
            "n_le_1e10",
            "median_residual",
        ],
        ascending=[
            False,
            False,
            True,
        ],
    )

    best_by_point = (
        df.sort_values(
            [
                "global_index",
                "residual_norm",
            ]
        )
        .groupby(
            "global_index",
            as_index=False,
        )
        .first()
    )

    still_bad = (
        best_by_point[
            best_by_point[
                "residual_norm"
            ]
            > CERT
        ]
        .copy()
    )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTDIR
        / "C10g_pointwise.csv",
        index=False,
    )

    summary.to_csv(
        OUTDIR
        / "C10g_summary.csv",
        index=False,
    )

    best_by_point.to_csv(
        OUTDIR
        / "C10g_best_setting_by_point.csv",
        index=False,
    )

    still_bad.to_csv(
        OUTDIR
        / "C10g_still_above_1e8.csv",
        index=False,
    )

    print()
    print(
        "=" * 120
    )

    print(
        "SETTING SUMMARY"
    )

    print(
        "=" * 120
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        "=" * 120
    )

    print(
        "BEST AVAILABLE SETTING PER POINT"
    )

    print(
        "=" * 120
    )

    print(
        "points with at least one "
        "setting <=1e-8 =",
        int(
            (
                best_by_point[
                    "residual_norm"
                ]
                <= CERT
            ).sum()
        ),
        "/",
        N_POINTS,
    )

    print(
        "points with at least one "
        "setting <=1e-10 =",
        int(
            (
                best_by_point[
                    "residual_norm"
                ]
                <= STRICT
            ).sum()
        ),
        "/",
        N_POINTS,
    )

    print(
        "still >1e-8 under every setting =",
        len(
            still_bad
        ),
    )

    if len(
        still_bad
    ):

        cols = [
            "global_index",
            "branch",
            "Mach",
            "alpha",
            "source_family",
            "cr_candidate",
            "ci_candidate",
            "setting",
            "residual_norm",
            "baseline_residual",
            "improvement_factor",
        ]

        print()
        print(
            still_bad[
                cols
            ]
            .sort_values(
                "residual_norm",
                ascending=False,
            )
            .to_string(
                index=False
            )
        )

    status = {
        "stage":
            "C10g_unresolved_spectral_conditioning",

        "n_points":
            N_POINTS,

        "certification_threshold":
            CERT,

        "strict_threshold":
            STRICT,

        "best_single_setting":
            str(
                summary.iloc[
                    0
                ][
                    "setting"
                ]
            ),

        "best_single_setting_n_le_1e8":
            int(
                summary.iloc[
                    0
                ][
                    "n_le_1e8"
                ]
            ),

        "n_points_with_some_setting_le_1e8":
            int(
                (
                    best_by_point[
                        "residual_norm"
                    ]
                    <= CERT
                ).sum()
            ),

        "n_still_above_1e8":
            int(
                len(
                    still_bad
                )
            ),

        "status":
            "DIAGNOSTIC_COMPLETE"
    }

    (
        OUTDIR
        / "C10G_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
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
