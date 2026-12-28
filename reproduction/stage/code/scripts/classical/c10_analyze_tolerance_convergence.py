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
    / "tolerances"
    / "shards"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "convergence"
    / "tolerances"
    / "analysis"
)

CASES = [
    "tol_1e8",
    "tol_1e10",
    "tol_1e12",
]

REFERENCE = "tol_1e12"

L2_TOL = 1e-3
OVERLAP_TOL = 1e-5


def to_bool(s):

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
        float(x.max())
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
        float(x.min())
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

    if len(df) != 201:

        raise RuntimeError(
            "Expected 201 rows."
        )

    df["success"] = to_bool(
        df["success"]
    )

    df[
        "raw_parity_pass"
    ] = to_bool(
        df[
            "raw_parity_pass"
        ]
    )

    df["modal_pass"] = (
        df["success"]
        &
        (
            pd.to_numeric(
                df[
                    "full_aligned_modal_rel_l2"
                ],
                errors="coerce",
            )
            <= L2_TOL
        )
        &
        (
            pd.to_numeric(
                df[
                    "full_one_minus_overlap"
                ],
                errors="coerce",
            )
            <= OVERLAP_TOL
        )
        &
        (
            pd.to_numeric(
                df[
                    "core_aligned_modal_rel_l2"
                ],
                errors="coerce",
            )
            <= L2_TOL
        )
        &
        (
            pd.to_numeric(
                df[
                    "core_one_minus_overlap"
                ],
                errors="coerce",
            )
            <= OVERLAP_TOL
        )
    )

    refmask = (
        df[
            "tolerance_name"
        ]
        == REFERENCE
    )

    df.loc[
        refmask,
        "modal_pass",
    ] = df.loc[
        refmask,
        "success",
    ]

    summaries = []

    for name in CASES:

        q = df[
            df[
                "tolerance_name"
            ]
            == name
        ]

        summaries.append(
            {
                "tolerance_name":
                    name,

                "rtol":
                    float(
                        q[
                            "rtol"
                        ].iloc[0]
                    ),

                "atol":
                    float(
                        q[
                            "atol"
                        ].iloc[0]
                    ),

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

                "n_modal_pass":
                    int(
                        q[
                            "modal_pass"
                        ].sum()
                    ),

                "all_modal_pass":
                    bool(
                        q[
                            "modal_pass"
                        ].all()
                    ),

                "max_full_rel_l2":
                    finite_max(
                        q[
                            "full_aligned_modal_rel_l2"
                        ]
                    ),

                "min_full_overlap":
                    finite_min(
                        q[
                            "full_modal_overlap"
                        ]
                    ),

                "max_core_rel_l2":
                    finite_max(
                        q[
                            "core_aligned_modal_rel_l2"
                        ]
                    ),

                "min_core_overlap":
                    finite_min(
                        q[
                            "core_modal_overlap"
                        ]
                    ),

                "max_C9_residual":
                    finite_max(
                        q[
                            "residual_norm"
                        ]
                    ),

                "max_raw_parity_error":
                    finite_max(
                        q[
                            "raw_expected_parity_error"
                        ]
                    ),

                "max_total_nfev":
                    finite_max(
                        q[
                            "left_nfev"
                        ]
                        +
                        q[
                            "right_nfev"
                        ]
                    ),
            }
        )

    summary = pd.DataFrame(
        summaries
    )

    selected = None

    # Select loosest passing pair.
    for name in CASES:

        row = summary[
            summary[
                "tolerance_name"
            ]
            == name
        ].iloc[0]

        if bool(
            row[
                "all_modal_pass"
            ]
        ):

            selected = {
                "name":
                    name,

                "rtol":
                    float(
                        row[
                            "rtol"
                        ]
                    ),

                "atol":
                    float(
                        row[
                            "atol"
                        ]
                    ),
            }

            break

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTDIR
        / "C10c_pointwise.csv",
        index=False,
    )

    summary.to_csv(
        OUTDIR
        / "C10c_summary.csv",
        index=False,
    )

    status = {
        "stage":
            "C10c_tolerance_convergence",

        "extent":
            15.0,

        "max_step":
            0.4,

        "reference_tolerances": {
            "rtol": 1e-12,
            "atol": 1e-14,
        },

        "modal_rel_l2_threshold":
            L2_TOL,

        "one_minus_overlap_threshold":
            OVERLAP_TOL,

        "selected":
            selected,

        "status":
            (
                "PASS"
                if selected is not None
                else
                "NO_TOLERANCE_PAIR_PASSES"
            ),

        "spectral_eigenvalue":
            "fixed C9"
    }

    (
        OUTDIR
        / "C10C_STATUS.json"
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
        "Selected:",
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
