#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SHARDS = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "convergence"
    / "tolerance_refinement"
    / "shards"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "convergence"
    / "tolerance_refinement"
    / "analysis"
)

CASES = [
    "tol_1e8",
    "tol_1e10",
    "tol_1e11",
    "tol_1e12",
]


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

    if len(df) != 268:

        raise RuntimeError(
            "Expected 268 rows."
        )

    rows = []

    for name in CASES:

        q = df[
            df[
                "tolerance_name"
            ]
            == name
        ]

        success = (
            q["success"]
            .astype(str)
            .str.lower()
            .eq("true")
        )

        parity = (
            q[
                "raw_parity_pass"
            ]
            .astype(str)
            .str.lower()
            .eq("true")
        )

        rows.append(
            {
                "tolerance_name":
                    name,

                "rtol":
                    q[
                        "rtol"
                    ].iloc[0],

                "atol":
                    q[
                        "atol"
                    ].iloc[0],

                "n_success":
                    int(
                        success.sum()
                    ),

                "n_raw_parity_pass":
                    int(
                        parity.sum()
                    ),

                "max_raw_full_rel_l2":
                    finite_max(
                        q[
                            "raw_full_aligned_modal_rel_l2"
                        ]
                    ),

                "min_raw_full_overlap":
                    finite_min(
                        q[
                            "raw_full_modal_overlap"
                        ]
                    ),

                "max_raw_core_rel_l2":
                    finite_max(
                        q[
                            "raw_core_aligned_modal_rel_l2"
                        ]
                    ),

                "max_canonical_full_rel_l2":
                    finite_max(
                        q[
                            "canonical_full_aligned_modal_rel_l2"
                        ]
                    ),

                "max_residual_norm":
                    finite_max(
                        q[
                            "residual_norm"
                        ]
                    ),

                "max_residual_vector_drift_ref":
                    finite_max(
                        q[
                            "residual_vector_drift_ref"
                        ]
                    ),

                "max_raw_parity_error":
                    finite_max(
                        q[
                            "raw_expected_parity_error"
                        ]
                    ),

                "max_parity_error_delta_ref":
                    finite_max(
                        q[
                            "parity_error_delta_ref"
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
        rows
    )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTDIR
        / "C10c2_pointwise.csv",
        index=False,
    )

    summary.to_csv(
        OUTDIR
        / "C10c2_summary.csv",
        index=False,
    )

    print()
    print(
        summary.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
