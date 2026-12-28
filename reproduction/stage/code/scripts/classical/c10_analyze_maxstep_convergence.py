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
    / "max_step"
    / "shards"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "convergence"
    / "max_step"
    / "analysis"
)

MAX_STEPS = [
    0.40,
    0.20,
    0.10,
    0.05,
]

REFERENCE = 0.05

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

    if len(df) != 268:
        raise RuntimeError(
            f"Expected 268 rows, got {len(df)}"
        )

    df["success"] = to_bool(
        df["success"]
    )

    df["raw_parity_pass"] = (
        to_bool(
            df[
                "raw_parity_pass"
            ]
        )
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

    refmask = np.isclose(
        df["max_step"],
        REFERENCE,
    )

    df.loc[
        refmask,
        "modal_pass",
    ] = df.loc[
        refmask,
        "success",
    ]

    summary_rows = []

    for h in MAX_STEPS:

        q = df[
            np.isclose(
                df["max_step"],
                h,
            )
        ]

        summary_rows.append(
            {
                "max_step":
                    h,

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
            }
        )

    summary = pd.DataFrame(
        summary_rows
    )

    selected = None

    # We want the LARGEST max_step that passes.
    for h in MAX_STEPS:

        row = summary[
            np.isclose(
                summary["max_step"],
                h,
            )
        ].iloc[0]

        if bool(
            row[
                "all_modal_pass"
            ]
        ):

            selected = h
            break

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTDIR
        / "C10b_pointwise.csv",
        index=False,
    )

    summary.to_csv(
        OUTDIR
        / "C10b_summary.csv",
        index=False,
    )

    status = {
        "stage":
            "C10b_max_step_convergence",

        "extent":
            15.0,

        "reference_max_step":
            REFERENCE,

        "modal_rel_l2_threshold":
            L2_TOL,

        "one_minus_overlap_threshold":
            OVERLAP_TOL,

        "selected_max_step":
            selected,

        "status":
            (
                "PASS"
                if selected is not None
                else
                "NO_MAX_STEP_PASSES"
            ),

        "spectral_eigenvalue":
            "fixed C9"
    }

    (
        OUTDIR
        / "C10B_STATUS.json"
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
        "Selected max_step:",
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
