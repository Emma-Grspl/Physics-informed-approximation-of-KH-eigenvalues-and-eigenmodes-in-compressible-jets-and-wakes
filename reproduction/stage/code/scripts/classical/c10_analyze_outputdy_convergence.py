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
    / "convergence"
    / "output_dy"
    / "shards"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "convergence"
    / "output_dy"
    / "analysis"
)

OUTPUT_DYS = [
    0.04,
    0.02,
    0.01,
    0.005,
]

REFERENCE_DY = 0.005

P_TOL = 1e-3
DP_TOL = 1e-3
OVERLAP_TOL = 1e-5


def bool_series(s):

    return (
        s.astype(str)
        .str.lower()
        .eq("true")
    )


def finite_max(s):

    x = pd.to_numeric(
        s,
        errors="coerce",
    )

    x = x[
        np.isfinite(x)
    ]

    return (
        float(
            x.max()
        )
        if len(x)
        else np.nan
    )


def finite_min(s):

    x = pd.to_numeric(
        s,
        errors="coerce",
    )

    x = x[
        np.isfinite(x)
    ]

    return (
        float(
            x.min()
        )
        if len(x)
        else np.nan
    )


def main():

    files = sorted(
        SHARDS.glob(
            "task_*.csv"
        )
    )

    print(
        "Shards:",
        len(files),
    )

    if len(files) != 67:

        raise RuntimeError(
            "Expected 67 shards."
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
    )

    if len(df) != 268:

        raise RuntimeError(
            f"Expected 268 rows, "
            f"got {len(df)}."
        )

    df[
        "success"
    ] = bool_series(
        df[
            "success"
        ]
    )

    df[
        "raw_parity_pass"
    ] = bool_series(
        df[
            "raw_parity_pass"
        ]
    )

    df[
        "grid_pass"
    ] = (
        df[
            "success"
        ]
        &
        (
            pd.to_numeric(
                df[
                    "full_pressure_rel_l2"
                ],
                errors="coerce",
            )
            <= P_TOL
        )
        &
        (
            pd.to_numeric(
                df[
                    "full_pressure_prime_rel_l2"
                ],
                errors="coerce",
            )
            <= DP_TOL
        )
        &
        (
            pd.to_numeric(
                df[
                    "full_one_minus_pressure_overlap"
                ],
                errors="coerce",
            )
            <= OVERLAP_TOL
        )
        &
        (
            pd.to_numeric(
                df[
                    "core_pressure_rel_l2"
                ],
                errors="coerce",
            )
            <= P_TOL
        )
        &
        (
            pd.to_numeric(
                df[
                    "core_pressure_prime_rel_l2"
                ],
                errors="coerce",
            )
            <= DP_TOL
        )
    )

    refmask = np.isclose(
        df[
            "output_dy"
        ],
        REFERENCE_DY,
    )

    df.loc[
        refmask,
        "grid_pass",
    ] = df.loc[
        refmask,
        "success",
    ]

    rows = []

    for dy in OUTPUT_DYS:

        q = df[
            np.isclose(
                df[
                    "output_dy"
                ],
                dy,
            )
        ]

        rows.append(
            {
                "output_dy":
                    dy,

                "n_points":
                    len(q),

                "n_success":
                    int(
                        q[
                            "success"
                        ].sum()
                    ),

                "n_raw_parity_pass":
                    int(
                        q[
                            "raw_parity_pass"
                        ].sum()
                    ),

                "n_grid_pass":
                    int(
                        q[
                            "grid_pass"
                        ].sum()
                    ),

                "all_grid_pass":
                    bool(
                        q[
                            "grid_pass"
                        ].all()
                    ),

                "min_n_mode_points":
                    int(
                        pd.to_numeric(
                            q[
                                "n_mode_points"
                            ],
                            errors="coerce",
                        ).min()
                    ),

                "max_n_mode_points":
                    int(
                        pd.to_numeric(
                            q[
                                "n_mode_points"
                            ],
                            errors="coerce",
                        ).max()
                    ),

                "max_full_pressure_rel_l2":
                    finite_max(
                        q[
                            "full_pressure_rel_l2"
                        ]
                    ),

                "max_full_pressure_prime_rel_l2":
                    finite_max(
                        q[
                            "full_pressure_prime_rel_l2"
                        ]
                    ),

                "min_full_pressure_overlap":
                    finite_min(
                        q[
                            "full_pressure_overlap"
                        ]
                    ),

                "max_core_pressure_rel_l2":
                    finite_max(
                        q[
                            "core_pressure_rel_l2"
                        ]
                    ),

                "max_core_pressure_prime_rel_l2":
                    finite_max(
                        q[
                            "core_pressure_prime_rel_l2"
                        ]
                    ),

                "max_raw_parity_error":
                    finite_max(
                        q[
                            "raw_expected_parity_error"
                        ]
                    ),

                "max_C9_residual":
                    finite_max(
                        q[
                            "residual_norm"
                        ]
                    ),
            }
        )

    summary = pd.DataFrame(
        rows
    )

    selected = None

    # Coarsest grid that passes all points.
    for dy in OUTPUT_DYS:

        row = summary[
            np.isclose(
                summary[
                    "output_dy"
                ],
                dy,
            )
        ].iloc[0]

        if bool(
            row[
                "all_grid_pass"
            ]
        ):

            selected = float(
                dy
            )

            break

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTDIR
        / "C10d_pointwise.csv",
        index=False,
    )

    summary.to_csv(
        OUTDIR
        / "C10d_summary.csv",
        index=False,
    )

    status = {
        "stage":
            "C10d_output_grid_convergence",

        "extent":
            15.0,

        "max_step":
            0.4,

        "rtol":
            1e-12,

        "atol":
            1e-14,

        "reference_output_dy":
            REFERENCE_DY,

        "criteria": {
            "pressure_relative_L2":
                P_TOL,

            "pressure_prime_relative_L2":
                DP_TOL,

            "one_minus_pressure_overlap":
                OVERLAP_TOL
        },

        "selected_output_dy":
            selected,

        "status":
            (
                "PASS"
                if selected is not None
                else
                "NO_OUTPUT_GRID_PASSES"
            ),

        "spectral_eigenvalue":
            "fixed C9"
    }

    (
        OUTDIR
        / "C10D_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print()
    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        "Selected output_dy:",
        selected,
    )

    print(
        "Status:",
        status[
            "status"
        ],
    )


if __name__ == "__main__":
    main()
