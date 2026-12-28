#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SPECTRUM = (
    ROOT
    / "results/classical/global_v1/"
    / "augmented_reference/"
    / "C11E_spectrum_all.csv"
)

MANIFEST_DIR = (
    ROOT
    / "assets/manifests/"
    / "classical_global_v1"
)


def main():

    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        SPECTRUM
    )

    df = df[
        df[
            "C10_validation_class"
        ]
        == "C11d_C1_recovered"
    ].copy()

    if len(df) != 462:
        raise RuntimeError(
            f"Expected 462 recovered rows, got {len(df)}."
        )

    df = df.sort_values(
        [
            "branch",
            "Mach",
            "alpha",
        ]
    ).reset_index(
        drop=True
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
            group.sort_values("alpha")
            .reset_index(drop=True)
        )

        filename = (
            f"mode_pressure_recovered_"
            f"{branch}_slice_{slice_id:04d}.npz"
        )

        slice_rows.append(
            {
                "slice_id":
                    slice_id,

                "branch":
                    branch,

                "Mach":
                    float(Mach),

                "n_modes":
                    len(group),

                "alpha_min":
                    float(
                        group["alpha"].min()
                    ),

                "alpha_max":
                    float(
                        group["alpha"].max()
                    ),

                "slice_file":
                    filename,
            }
        )

        for k, row in group.iterrows():

            index_rows.append(
                {
                    "global_index":
                        int(
                            row["global_index"]
                        ),

                    "branch":
                        branch,

                    "Mach":
                        float(Mach),

                    "alpha":
                        float(
                            row["alpha"]
                        ),

                    "cr":
                        float(
                            row["cr_final"]
                        ),

                    "ci":
                        float(
                            row["ci_final"]
                        ),

                    "expected_parity":
                        (
                            "odd"
                            if branch == "A"
                            else "even"
                        ),

                    "slice_id":
                        slice_id,

                    "slice_file":
                        filename,

                    "row_in_slice":
                        k,
                }
            )

        slice_id += 1

    manifest = pd.DataFrame(
        slice_rows
    )

    index = pd.DataFrame(
        index_rows
    )

    if len(manifest) != 42:
        raise RuntimeError(
            f"Expected 42 Mach slices, got {len(manifest)}."
        )

    if len(index) != 462:
        raise RuntimeError(
            f"Expected 462 modal rows, got {len(index)}."
        )

    manifest.to_csv(
        MANIFEST_DIR
        / "C11F_RECOVERED_MODAL_SLICE_MANIFEST.csv",
        index=False,
    )

    index.to_csv(
        MANIFEST_DIR
        / "C11F_RECOVERED_MODAL_INDEX.csv",
        index=False,
    )

    status = {
        "stage":
            "C11f_recovered_modal_manifest",

        "status":
            "READY",

        "n_modes":
            462,

        "n_slices":
            int(
                len(manifest)
            ),

        "A_slices":
            int(
                (
                    manifest["branch"] == "A"
                ).sum()
            ),

        "B_slices":
            int(
                (
                    manifest["branch"] == "B"
                ).sum()
            ),
    }

    (
        MANIFEST_DIR
        / "C11F_RECOVERED_MODAL_STATUS.json"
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


if __name__ == "__main__":
    main()
