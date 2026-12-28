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
    / "box_fixed_c9"
    / "shards"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "convergence"
    / "box_fixed_c9"
    / "analysis"
)

BOXES = [
    15.0,
    20.0,
    30.0,
    40.0,
    60.0,
]

REFERENCE_BOX = 60.0

MODAL_L2_TOL = 1e-3
OVERLAP_TOL = 1e-5


def to_bool(x):

    return (
        x.astype(str)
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

    if len(df) != 335:

        raise RuntimeError(
            "Expected 335 rows."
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
            <= MODAL_L2_TOL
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
            <= MODAL_L2_TOL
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

    # L=60 compared with itself.
    df.loc[
        np.isclose(
            df["extent"],
            REFERENCE_BOX,
        ),
        "modal_pass",
    ] = df.loc[
        np.isclose(
            df["extent"],
            REFERENCE_BOX,
        ),
        "success",
    ]

    summaries = []

    for L in BOXES:

        q = df[
            np.isclose(
                df["extent"],
                L,
            )
        ]

        summaries.append(
            {
                "extent":
                    L,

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

                "max_boundary_amplitude":
                    finite_max(
                        q[
                            "boundary_amplitude_diagnostic"
                        ]
                    ),
            }
        )

    summary = pd.DataFrame(
        summaries
    )

    selected = None

    for L in BOXES:

        if np.isclose(
            L,
            REFERENCE_BOX,
        ):
            continue

        row = summary[
            np.isclose(
                summary[
                    "extent"
                ],
                L,
            )
        ].iloc[0]

        if bool(
            row[
                "all_modal_pass"
            ]
        ):

            selected = L
            break

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTDIR
        / "C10a2_pointwise.csv",
        index=False,
    )

    summary.to_csv(
        OUTDIR
        / "C10a2_summary.csv",
        index=False,
    )

    status = {
        "stage":
            "C10a2_fixed_C9_box_convergence",

        "reference_extent":
            REFERENCE_BOX,

        "modal_rel_l2_threshold":
            MODAL_L2_TOL,

        "one_minus_overlap_threshold":
            OVERLAP_TOL,

        "selected_extent":
            selected,

        "status":
            (
                "PASS"
                if selected is not None
                else
                "NO_BOX_PASSES"
            ),

        "spectral_root_solver":
            "not used",

        "spectral_eigenvalue":
            "fixed C9",

        "raw_parity":
            "diagnostic retained independently of modal convergence"
    }

    (
        OUTDIR
        / "C10A2_STATUS.json"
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
        "Selected extent:",
        selected,
    )

    print(
        "Status:",
        status["status"],
    )


if __name__ == "__main__":
    main()
