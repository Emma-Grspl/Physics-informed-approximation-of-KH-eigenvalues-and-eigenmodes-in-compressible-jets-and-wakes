#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SPECTRUM = (
    ROOT
    / "classical_ref/spectral/C10/"
    / "reference_jet_all_full.csv"
)

OUTDIR = (
    ROOT
    / "assets/manifests/"
    / "classical_global_v1"
)

PROD = (
    ROOT
    / "results/classical/global_v1/"
    / "modal_production"
)


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PROD.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        SPECTRUM
    )

    if len(df) != 8750:
        raise RuntimeError(
            f"Expected 8750 roots, got {len(df)}."
        )

    branch_order = {
        "A": 0,
        "B": 1,
    }

    df["_branch_order"] = (
        df["branch"]
        .map(branch_order)
    )

    if df[
        "_branch_order"
    ].isna().any():

        raise RuntimeError(
            "Unexpected branch."
        )

    df = (
        df.sort_values(
            [
                "_branch_order",
                "Mach",
                "alpha",
            ]
        )
        .drop(
            columns=[
                "_branch_order"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    df.insert(
        0,
        "mode_row",
        np.arange(
            len(df),
            dtype=int,
        ),
    )

    slice_rows = []
    index_rows = []

    slice_id = 0

    for (
        branch,
        Mach,
    ), group in df.groupby(
        [
            "branch",
            "Mach",
        ],
        sort=False,
    ):

        group = (
            group.sort_values(
                "alpha"
            )
            .copy()
        )

        positions = (
            group[
                "mode_row"
            ]
            .to_numpy(
                dtype=int
            )
        )

        if not np.array_equal(
            positions,
            np.arange(
                positions[0],
                positions[-1] + 1,
            ),
        ):
            raise RuntimeError(
                "Non-contiguous slice."
            )

        filename = (
            f"mode_pressure_"
            f"{branch}_slice_"
            f"{slice_id:04d}.npz"
        )

        start = int(
            positions[0]
        )

        stop = int(
            positions[-1] + 1
        )

        slice_rows.append(
            {
                "slice_id":
                    slice_id,

                "branch":
                    str(branch),

                "Mach":
                    float(Mach),

                "start_row":
                    start,

                "stop_row":
                    stop,

                "n_modes":
                    int(
                        len(group)
                    ),

                "alpha_min":
                    float(
                        group[
                            "alpha"
                        ].min()
                    ),

                "alpha_max":
                    float(
                        group[
                            "alpha"
                        ].max()
                    ),

                "slice_file":
                    filename,
            }
        )

        expected_parity = (
            "odd"
            if branch == "A"
            else "even"
        )

        for row_in_slice, row in enumerate(
            group.itertuples(
                index=False
            )
        ):

            index_rows.append(
                {
                    "mode_row":
                        int(
                            row.mode_row
                        ),

                    "global_index":
                        int(
                            row.global_index
                        ),

                    "branch":
                        str(
                            row.branch
                        ),

                    "Mach":
                        float(
                            row.Mach
                        ),

                    "alpha":
                        float(
                            row.alpha
                        ),

                    "cr":
                        float(
                            row.cr_final
                        ),

                    "ci":
                        float(
                            row.ci_final
                        ),

                    "expected_parity":
                        expected_parity,

                    "slice_id":
                        slice_id,

                    "slice_file":
                        filename,

                    "row_in_slice":
                        row_in_slice,
                }
            )

        slice_id += 1

    slices = pd.DataFrame(
        slice_rows
    )

    index = pd.DataFrame(
        index_rows
    ).sort_values(
        "mode_row"
    )

    if len(index) != 8750:
        raise RuntimeError(
            "Modal index does not contain 8750 points."
        )

    if index[
        "global_index"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate global indices."
        )

    slices.to_csv(
        OUTDIR
        / "C11_MODAL_SLICE_MANIFEST.csv",
        index=False,
    )

    index.to_csv(
        OUTDIR
        / "C11_MODAL_PRODUCTION_INDEX.csv",
        index=False,
    )

    status = {
        "stage":
            "C11a_modal_manifest",

        "n_modes":
            int(
                len(index)
            ),

        "n_slices":
            int(
                len(slices)
            ),

        "branch_A_modes":
            int(
                (
                    index[
                        "branch"
                    ]
                    == "A"
                ).sum()
            ),

        "branch_B_modes":
            int(
                (
                    index[
                        "branch"
                    ]
                    == "B"
                ).sum()
            ),

        "branch_A_slices":
            int(
                (
                    slices[
                        "branch"
                    ]
                    == "A"
                ).sum()
            ),

        "branch_B_slices":
            int(
                (
                    slices[
                        "branch"
                    ]
                    == "B"
                ).sum()
            ),

        "storage":
            "one compressed NPZ per branch/Mach slice",

        "expected_grid":
            {
                "y_min":
                    -15.0,

                "y_max":
                    15.0,

                "dy":
                    0.04,

                "n_y":
                    751,
            },

        "status":
            "READY",
    }

    (
        OUTDIR
        / "C11_MODAL_MANIFEST_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print(
        json.dumps(
            status,
            indent=2,
        )
    )

    print()
    print(
        "First A slice:"
    )

    print(
        slices[
            slices[
                "branch"
            ]
            == "A"
        ]
        .head(1)
        .to_string(
            index=False
        )
    )

    print()
    print(
        "First B slice:"
    )

    print(
        slices[
            slices[
                "branch"
            ]
            == "B"
        ]
        .head(1)
        .to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
