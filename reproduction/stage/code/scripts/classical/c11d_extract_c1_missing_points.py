#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

def find_c1_atlas():

    wanted_M = np.round(
        np.arange(
            0.0,
            1.0001,
            0.05,
        ),
        10,
    )

    wanted_alpha = np.round(
        np.arange(
            0.05,
            0.6501,
            0.05,
        ),
        10,
    )

    candidates = sorted(
        ROOT.rglob(
            "table_jet_atlas_coarse_full_all.csv"
        )
    )

    matches = []

    for candidate in candidates:

        try:

            df = pd.read_csv(
                candidate
            )

        except Exception:

            continue

        required = {
            "branch",
            "Mach",
            "alpha",
            "cr",
            "ci",
        }

        if not required.issubset(
            df.columns
        ):

            continue

        q = df[
            df[
                "branch"
            ].astype(str).isin(
                [
                    "A",
                    "B",
                ]
            )
            &
            pd.to_numeric(
                df[
                    "Mach"
                ],
                errors="coerce",
            ).round(10).isin(
                wanted_M
            )
            &
            pd.to_numeric(
                df[
                    "alpha"
                ],
                errors="coerce",
            ).round(10).isin(
                wanted_alpha
            )
        ].copy()

        coords = (
            q[
                [
                    "branch",
                    "Mach",
                    "alpha",
                ]
            ]
            .drop_duplicates()
        )

        if len(
            coords
        ) != 546:

            continue

        if "accepted" in q.columns:

            accepted = (
                q[
                    "accepted"
                ]
                .astype(str)
                .str.lower()
                .isin(
                    [
                        "true",
                        "1",
                        "yes",
                    ]
                )
            )

            accepted_coords = (
                q.loc[
                    accepted,
                    [
                        "branch",
                        "Mach",
                        "alpha",
                    ],
                ]
                .drop_duplicates()
            )

            if len(
                accepted_coords
            ) != 546:

                continue

        matches.append(
            candidate
        )

    if len(matches) != 1:

        print(
            "C1 candidates matching "
            "the 546-point central atlas:"
        )

        for candidate in matches:

            print(
                " -",
                candidate,
            )

        raise RuntimeError(
            "Expected exactly one "
            "546-point C1 central atlas, "
            f"found {len(matches)}."
        )

    print(
        "Using C1 central atlas:",
        matches[0],
    )

    return matches[0]


C1 = find_c1_atlas()

C10 = (
    ROOT
    / "classical_ref/spectral/C10/"
    / "reference_jet_all_full.csv"
)

OUT = (
    ROOT
    / "assets/manifests/classical_global_v1/"
    / "C11D_C1_MISSING_POINTS.csv"
)

STATUS = (
    ROOT
    / "assets/manifests/classical_global_v1/"
    / "C11D_C1_MISSING_STATUS.json"
)


def as_bool(s):
    return (
        s.astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )


def main():

    c1 = pd.read_csv(C1)
    c10 = pd.read_csv(C10)

    print("C1 columns:")
    print(list(c1.columns))
    print()

    if "accepted" in c1.columns:
        c1 = c1[
            as_bool(c1["accepted"])
        ].copy()

    c1["branch"] = c1["branch"].astype(str)
    c1["Mach"] = pd.to_numeric(c1["Mach"])
    c1["alpha"] = pd.to_numeric(c1["alpha"])

    # Exact central-grid targets absent from C10:
    # alpha = 0.10, 0.15, ..., 0.60
    wanted_alpha = np.round(
        np.arange(
            0.10,
            0.6001,
            0.05,
        ),
        10,
    )

    wanted_Mach = np.round(
        np.arange(
            0.0,
            1.0001,
            0.05,
        ),
        10,
    )

    q = c1[
        c1["branch"].isin(
            ["A", "B"]
        )
        &
        c1["Mach"].round(10).isin(
            wanted_Mach
        )
        &
        c1["alpha"].round(10).isin(
            wanted_alpha
        )
    ].copy()

    # Check historical parity if available.
    parity_col = None

    for name in [
        "preferred_parity",
        "pressure_parity",
        "parity",
    ]:
        if name in q.columns:
            parity_col = name
            break

    if parity_col is not None:

        expected = q["branch"].map(
            {
                "A": "odd",
                "B": "even",
            }
        )

        mismatch = (
            q[parity_col]
            .astype(str)
            .str.lower()
            != expected
        )

        if mismatch.any():
            print(
                q.loc[
                    mismatch,
                    [
                        "branch",
                        "Mach",
                        "alpha",
                        parity_col,
                    ],
                ]
            )
            raise RuntimeError(
                "Historical parity mismatch."
            )

    # Ensure these coordinates really are absent from C10.
    c10_keys = set(
        zip(
            c10["branch"].astype(str),
            c10["Mach"].round(10),
            c10["alpha"].round(10),
        )
    )

    q["already_in_C10"] = [
        (
            str(b),
            round(float(M), 10),
            round(float(a), 10),
        )
        in c10_keys
        for b, M, a in zip(
            q["branch"],
            q["Mach"],
            q["alpha"],
        )
    ]

    if q["already_in_C10"].any():

        print(
            q[
                q["already_in_C10"]
            ][
                [
                    "branch",
                    "Mach",
                    "alpha",
                ]
            ]
        )

        raise RuntimeError(
            "Some recovery points already exist in C10."
        )

    q = q.sort_values(
        [
            "branch",
            "Mach",
            "alpha",
        ]
    ).reset_index(
        drop=True
    )

    q.insert(
        0,
        "recovery_index",
        np.arange(
            len(q),
            dtype=int,
        ),
    )

    if len(q) != 462:
        raise RuntimeError(
            f"Expected 462 points, got {len(q)}."
        )

    expected_per_branch = (
        q.groupby("branch")
        .size()
        .to_dict()
    )

    if expected_per_branch != {
        "A": 231,
        "B": 231,
    }:
        raise RuntimeError(
            f"Unexpected branch counts: "
            f"{expected_per_branch}"
        )

    OUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    q.to_csv(
        OUT,
        index=False,
    )

    status = {
        "stage":
            "C11d_extract_c1_missing_points",

        "status":
            "READY",

        "n_points":
            int(len(q)),

        "branch_A":
            int(
                (
                    q["branch"] == "A"
                ).sum()
            ),

        "branch_B":
            int(
                (
                    q["branch"] == "B"
                ).sum()
            ),

        "Mach_min":
            float(
                q["Mach"].min()
            ),

        "Mach_max":
            float(
                q["Mach"].max()
            ),

        "alpha_values":
            sorted(
                q["alpha"]
                .unique()
                .tolist()
            ),

        "source":
            str(C1.relative_to(ROOT)),
    }

    STATUS.write_text(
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
        q[
            [
                "recovery_index",
                "branch",
                "Mach",
                "alpha",
                "cr",
                "ci",
            ]
        ]
        .head(30)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
