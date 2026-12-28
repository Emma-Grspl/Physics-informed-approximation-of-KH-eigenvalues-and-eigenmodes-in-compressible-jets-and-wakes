#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd

from base_flows.profiles import (
    BickleyJet,
)

from classical_solver.riccati_shooting import (
    SolverSettings,
    matching_residual,
)


ROOT = Path(__file__).resolve().parents[3]

INPUT = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "convergence"
    / "box"
    / "analysis"
    / "C10a_box_pointwise.csv"
)

OUT = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "convergence"
    / "box"
    / "analysis"
    / "C10a_C9_direct_residual_audit.csv"
)

BOXES = [
    15.0,
    20.0,
    30.0,
    40.0,
    60.0,
]

JET = BickleyJet()

METHOD = "DOP853"


def scalar_dict(d):

    result = {}

    for key, value in d.items():

        if np.isscalar(value):

            try:
                result[
                    f"residual_{key}"
                ] = float(value)

            except (
                TypeError,
                ValueError,
            ):
                result[
                    f"residual_{key}"
                ] = value

    return result


def main():

    df = pd.read_csv(
        INPUT
    )

    accepted = (
        df["root_accepted"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    bad_ids = sorted(
        df.loc[
            ~accepted,
            "calibration_index",
        ]
        .astype(int)
        .unique()
    )

    print(
        "Physical points with at least "
        "one root failure:",
        len(bad_ids),
    )

    points = (
        df[
            df["calibration_index"]
            .isin(bad_ids)
        ]
        .sort_values(
            [
                "calibration_index",
                "extent",
            ]
        )
        .drop_duplicates(
            "calibration_index"
        )
    )

    rows = []

    for _, p in points.iterrows():

        idx = int(
            p["calibration_index"]
        )

        branch = str(
            p["branch"]
        )

        Mach = float(
            p["Mach"]
        )

        alpha = float(
            p["alpha"]
        )

        c = complex(
            float(
                p["C9_cr"]
            ),
            float(
                p["C9_ci"]
            ),
        )

        print()
        print(
            "=" * 100
        )

        print(
            f"index={idx} "
            f"branch={branch} "
            f"M={Mach:.9g} "
            f"alpha={alpha:.9g} "
            f"C9=({c.real:.12e},"
            f"{c.imag:.12e})"
        )

        for L in BOXES:

            settings = (
                SolverSettings(
                    name=(
                        f"C10a_direct_"
                        f"L{L:g}"
                    ),
                    extent=L,
                    matching_y=1.0,
                    max_step=0.10,
                    rtol=1.0e-12,
                    atol=1.0e-14,
                )
            )

            base = {
                "calibration_index":
                    idx,

                "branch":
                    branch,

                "Mach":
                    Mach,

                "alpha":
                    alpha,

                "C9_cr":
                    c.real,

                "C9_ci":
                    c.imag,

                "extent":
                    L,
            }

            try:

                result = (
                    matching_residual(
                        Mach=Mach,
                        alpha=alpha,
                        c=c,
                        base_flow=JET,
                        settings=settings,
                        method=METHOD,
                    )
                )

                row = {
                    **base,
                    **scalar_dict(
                        result
                    ),
                }

                print(
                    f"L={L:g}",
                    result,
                )

            except Exception as exc:

                row = {
                    **base,

                    "exception":
                        (
                            f"{type(exc).__name__}: "
                            f"{exc}"
                        ),
                }

                print(
                    f"L={L:g} ERROR:",
                    repr(exc),
                )

            rows.append(
                row
            )

    out = pd.DataFrame(
        rows
    )

    OUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    out.to_csv(
        OUT,
        index=False,
    )

    print()
    print(
        "Wrote:",
        OUT,
    )


if __name__ == "__main__":
    main()
