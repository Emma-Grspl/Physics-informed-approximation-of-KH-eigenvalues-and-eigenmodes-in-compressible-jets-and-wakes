#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(".")

SRC = (
    ROOT
    / "results/learning/global_pinn"
    / "C18_strict_audit_v3"
)

OUT = (
    ROOT
    / "results/learning/global_pinn"
    / "C19_spectral_diagnostics"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


RUNS = {
    "A":
        (
            SRC
            / "A_N035_seed12345_steps10000"
            / "pointwise.csv"
        ),

    "B":
        (
            SRC
            / "B_N020_seed12345_steps10000"
            / "pointwise.csv"
        ),
}


all_rows = []


for branch, path in (
    RUNS.items()
):

    df = pd.read_csv(
        path,
        low_memory=False,
    ).copy()


    required = {
        "global_index",
        "Mach",
        "alpha",
        "cr_ref",
        "ci_ref",
    }


    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise RuntimeError(
            f"{path}: missing "
            f"{sorted(missing)}"
        )


    pieces = []


    for mach, g in df.groupby(
        "Mach",
        sort=True,
    ):

        g = (
            g
            .sort_values(
                "alpha"
            )
            .copy()
        )


        if len(g) < 3:
            continue


        alpha = (
            g[
                "alpha"
            ]
            .to_numpy(
                dtype=float
            )
        )

        cr = (
            g[
                "cr_ref"
            ]
            .to_numpy(
                dtype=float
            )
        )

        ci = (
            g[
                "ci_ref"
            ]
            .to_numpy(
                dtype=float
            )
        )


        if np.any(
            np.diff(alpha)
            <= 0.0
        ):
            continue


        g[
            "dcr_dalpha"
        ] = np.gradient(
            cr,
            alpha,
        )

        g[
            "dci_dalpha"
        ] = np.gradient(
            ci,
            alpha,
        )


        g[
            "dc_dalpha_norm"
        ] = np.hypot(
            g[
                "dcr_dalpha"
            ],
            g[
                "dci_dalpha"
            ],
        )


        pieces.append(
            g
        )


    geom = pd.concat(
        pieces,
        ignore_index=True,
    )


    if branch == "A":

        geom[
            "target_region"
        ] = (
            geom[
                "alpha"
            ]
            <= 0.02
        )

    else:

        geom[
            "target_region"
        ] = (
            geom[
                "Mach"
            ]
            .between(
                0.25,
                0.55,
            )
            &
            (
                geom[
                    "alpha"
                ]
                >= 0.90
            )
        )


    geom[
        "branch"
    ] = branch


    all_rows.append(
        geom[
            [
                "branch",
                "global_index",
                "Mach",
                "alpha",
                "cr_ref",
                "ci_ref",
                "dcr_dalpha",
                "dci_dalpha",
                "dc_dalpha_norm",
                "target_region",
            ]
        ]
    )


result = pd.concat(
    all_rows,
    ignore_index=True,
)


result.to_csv(
    OUT
    / "C19_REFERENCE_ALPHA_GRADIENTS.csv",
    index=False,
)


print()
print("=" * 150)
print(
    "C19 — REFERENCE SPECTRAL GEOMETRY"
)
print("=" * 150)


for branch in [
    "A",
    "B",
]:

    x = (
        result[
            result[
                "branch"
            ]
            == branch
        ]
    )

    target = (
        x[
            x[
                "target_region"
            ]
        ]
    )


    print()
    print(
        f"[{branch}]"
    )

    print(
        "GLOBAL:"
    )

    print(
        "  median |dc/dalpha| =",
        x[
            "dc_dalpha_norm"
        ].median(),
    )

    print(
        "  p95    |dc/dalpha| =",
        x[
            "dc_dalpha_norm"
        ].quantile(
            0.95
        ),
    )

    print(
        "  max    |dc/dalpha| =",
        x[
            "dc_dalpha_norm"
        ].max(),
    )


    print(
        "TARGET REGION:"
    )

    print(
        "  n =",
        len(target),
    )

    print(
        "  median |dc/dalpha| =",
        target[
            "dc_dalpha_norm"
        ].median(),
    )

    print(
        "  p95    |dc/dalpha| =",
        target[
            "dc_dalpha_norm"
        ].quantile(
            0.95
        ),
    )

    print(
        "  max    |dc/dalpha| =",
        target[
            "dc_dalpha_norm"
        ].max(),
    )


    print()
    print(
        "TOP 20 REFERENCE GRADIENTS "
        "IN TARGET REGION:"
    )

    print(
        target
        .sort_values(
            "dc_dalpha_norm",
            ascending=False,
        )
        .head(20)
        [
            [
                "global_index",
                "Mach",
                "alpha",
                "cr_ref",
                "ci_ref",
                "dcr_dalpha",
                "dci_dalpha",
                "dc_dalpha_norm",
            ]
        ]
        .to_string(
            index=False
        )
    )


print()
print(
    "Saved:",
    OUT
    / "C19_REFERENCE_ALPHA_GRADIENTS.csv"
)
