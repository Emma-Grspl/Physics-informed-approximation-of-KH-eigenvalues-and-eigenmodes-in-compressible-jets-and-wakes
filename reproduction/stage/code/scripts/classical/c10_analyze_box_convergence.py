#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

CALIB = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "calibration"
    / "calibration_points.csv"
)

SHARDS = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "convergence"
    / "box"
    / "shards"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "convergence"
    / "box"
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


THRESH = {
    "spectral_delta_Lref":
        1.0e-8,

    "full_aligned_modal_rel_l2":
        1.0e-3,

    "full_one_minus_overlap":
        1.0e-5,

    "core_aligned_modal_rel_l2":
        1.0e-3,

    "core_one_minus_overlap":
        1.0e-5,

    "raw_expected_parity_error":
        1.0e-6,
}


def finite_max(s):

    x = pd.to_numeric(
        s,
        errors="coerce",
    )

    x = x[
        np.isfinite(x)
    ]

    if len(x) == 0:
        return np.nan

    return float(
        x.max()
    )


def finite_min(s):

    x = pd.to_numeric(
        s,
        errors="coerce",
    )

    x = x[
        np.isfinite(x)
    ]

    if len(x) == 0:
        return np.nan

    return float(
        x.min()
    )


def main():

    expected_n = len(
        pd.read_csv(
            CALIB
        )
    )

    files = sorted(
        SHARDS.glob(
            "task_*.csv"
        )
    )

    print(
        "Expected tasks:",
        expected_n,
    )

    print(
        "Found shards:",
        len(files),
    )

    if len(files) != expected_n:

        raise RuntimeError(
            "Incomplete C10a shards."
        )

    data = pd.concat(
        [
            pd.read_csv(f)
            for f in files
        ],
        ignore_index=True,
    )

    expected_rows = (
        expected_n
        * len(BOXES)
    )

    print(
        "Rows:",
        len(data),
        "/",
        expected_rows,
    )

    if len(data) != expected_rows:

        raise RuntimeError(
            "Unexpected row count."
        )

    data[
        "root_accepted"
    ] = (
        data[
            "root_accepted"
        ]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    data[
        "raw_parity_pass"
    ] = (
        data[
            "raw_parity_pass"
        ]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    data[
        "point_pass"
    ] = False

    for idx, row in data.iterrows():

        if not bool(
            row[
                "root_accepted"
            ]
        ):
            continue

        if not bool(
            row[
                "raw_parity_pass"
            ]
        ):
            continue

        if (
            float(
                row[
                    "raw_expected_parity_error"
                ]
            )
            > THRESH[
                "raw_expected_parity_error"
            ]
        ):
            continue

        passed = True

        for key, tol in THRESH.items():

            if (
                key
                == "raw_expected_parity_error"
            ):
                continue

            value = float(
                row.get(
                    key,
                    np.nan,
                )
            )

            if (
                not np.isfinite(value)
                or value > tol
            ):
                passed = False
                break

        data.at[
            idx,
            "point_pass",
        ] = passed

    # Reference L itself is a self-comparison.
    ref_mask = (
        np.isclose(
            data["extent"],
            REFERENCE_BOX,
        )
    )

    data.loc[
        ref_mask,
        "point_pass",
    ] = (
        data.loc[
            ref_mask,
            "root_accepted",
        ]
        & data.loc[
            ref_mask,
            "raw_parity_pass",
        ]
        & (
            pd.to_numeric(
                data.loc[
                    ref_mask,
                    "raw_expected_parity_error",
                ],
                errors="coerce",
            )
            <= THRESH[
                "raw_expected_parity_error"
            ]
        )
    )

    summaries = []

    for extent in BOXES:

        q = data[
            np.isclose(
                data["extent"],
                extent,
            )
        ]

        summaries.append(
            {
                "extent":
                    extent,

                "n_points":
                    len(q),

                "n_root_accepted":
                    int(
                        q[
                            "root_accepted"
                        ].sum()
                    ),

                "n_parity_pass":
                    int(
                        q[
                            "raw_parity_pass"
                        ].sum()
                    ),

                "n_point_pass":
                    int(
                        q[
                            "point_pass"
                        ].sum()
                    ),

                "all_points_pass":
                    bool(
                        q[
                            "point_pass"
                        ].all()
                    ),

                "max_spectral_delta_C9":
                    finite_max(
                        q[
                            "spectral_delta_C9"
                        ]
                    ),

                "max_spectral_delta_Lref":
                    finite_max(
                        q[
                            "spectral_delta_Lref"
                        ]
                    ),

                "max_full_modal_rel_l2":
                    finite_max(
                        q[
                            "full_aligned_modal_rel_l2"
                        ]
                    ),

                "min_full_modal_overlap":
                    finite_min(
                        q[
                            "full_modal_overlap"
                        ]
                    ),

                "max_core_modal_rel_l2":
                    finite_max(
                        q[
                            "core_aligned_modal_rel_l2"
                        ]
                    ),

                "min_core_modal_overlap":
                    finite_min(
                        q[
                            "core_modal_overlap"
                        ]
                    ),

                "max_raw_parity_error":
                    finite_max(
                        q[
                            "raw_expected_parity_error"
                        ]
                    ),

                "max_gamma_mismatch":
                    finite_max(
                        q[
                            "gamma_mismatch_at_match"
                        ]
                    ),

                "max_boundary_amplitude_diagnostic":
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

    for extent in BOXES:

        if np.isclose(
            extent,
            REFERENCE_BOX,
        ):
            continue

        row = summary[
            np.isclose(
                summary["extent"],
                extent,
            )
        ].iloc[0]

        if bool(
            row[
                "all_points_pass"
            ]
        ):

            selected = float(
                extent
            )
            break

    failures = data[
        ~data[
            "point_pass"
        ]
    ].copy()

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data.to_csv(
        OUTDIR
        / "C10a_box_pointwise.csv",
        index=False,
    )

    summary.to_csv(
        OUTDIR
        / "C10a_box_summary.csv",
        index=False,
    )

    failures.to_csv(
        OUTDIR
        / "C10a_box_failures.csv",
        index=False,
    )

    status = {
        "stage":
            "C10a_box_convergence",

        "n_calibration_points":
            expected_n,

        "reference_extent":
            REFERENCE_BOX,

        "thresholds":
            THRESH,

        "selected_extent":
            selected,

        "status":
            (
                "PASS"
                if selected is not None
                else
                "NO_BOX_PASSES"
            ),

        "boundary_amplitude":
            "diagnostic_only",
    }

    (
        OUTDIR
        / "C10A_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print()
    print(
        "=" * 110
    )
    print(
        "C10a — BOX CONVERGENCE"
    )
    print(
        "=" * 110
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

    print()

    print(
        "Failures:",
        len(failures),
    )


if __name__ == "__main__":
    main()
