#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

C9 = (
    ROOT
    / "classical_ref"
    / "spectral"
    / "C9"
)

OUT = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "calibration"
    / "calibration_points.csv"
)


TARGET_MACHS = {
    "A": [
        0.00,
        0.50,
        0.90,
        1.00,
        1.10,
        1.50,
        1.90,
    ],
    "B": [
        0.00,
        0.50,
        0.90,
        1.00,
        1.10,
        1.35,
        1.48,
    ],
}


def nearest_mach(
    df: pd.DataFrame,
    target: float,
) -> float:

    values = np.sort(
        df["Mach"]
        .astype(float)
        .unique()
    )

    return float(
        values[
            np.argmin(
                np.abs(
                    values - target
                )
            )
        ]
    )


def nearest_alpha_row(
    q: pd.DataFrame,
    target: float,
):

    idx = (
        q["alpha"]
        .astype(float)
        .sub(target)
        .abs()
        .idxmin()
    )

    return q.loc[idx]


rows = []


for branch in ["A", "B"]:

    path = (
        C9
        / (
            "reference_jet_"
            f"branch{branch}_full.csv"
        )
    )

    df = pd.read_csv(path)

    for target_M in TARGET_MACHS[branch]:

        M = nearest_mach(
            df,
            target_M,
        )

        q = (
            df[
                np.isclose(
                    df["Mach"].astype(float),
                    M,
                    atol=1e-12,
                )
            ]
            .sort_values("alpha")
            .reset_index(drop=True)
        )

        if q.empty:
            raise RuntimeError(
                f"No rows for {branch=} {M=}"
            )

        candidates = []

        # Lowest resolved alpha.
        candidates.append(
            (
                q.iloc[0],
                "alpha_min",
            )
        )

        # Median-alpha point.
        alpha_med = float(
            q["alpha"].median()
        )

        candidates.append(
            (
                nearest_alpha_row(
                    q,
                    alpha_med,
                ),
                "alpha_median",
            )
        )

        # Most amplified point at this Mach.
        if "omega_i" in q.columns:

            idx_growth = (
                q["omega_i"]
                .astype(float)
                .idxmax()
            )

            candidates.append(
                (
                    q.loc[idx_growth],
                    "growth_peak",
                )
            )

        # Highest resolved alpha.
        candidates.append(
            (
                q.iloc[-1],
                "alpha_max",
            )
        )

        # Additional coverage at sonic M=1.
        if np.isclose(
            M,
            1.0,
            atol=1e-12,
        ):

            for quantile in [
                0.10,
                0.25,
                0.75,
                0.90,
            ]:

                target_alpha = float(
                    q["alpha"]
                    .quantile(quantile)
                )

                candidates.append(
                    (
                        nearest_alpha_row(
                            q,
                            target_alpha,
                        ),
                        (
                            "sonic_"
                            f"q{int(100*quantile):02d}"
                        ),
                    )
                )

        # Additional coverage close to B termination.
        if (
            branch == "B"
            and M >= 1.45
        ):

            for quantile in [
                0.10,
                0.25,
                0.75,
                0.90,
            ]:

                target_alpha = float(
                    q["alpha"]
                    .quantile(quantile)
                )

                candidates.append(
                    (
                        nearest_alpha_row(
                            q,
                            target_alpha,
                        ),
                        (
                            "terminal_B_"
                            f"q{int(100*quantile):02d}"
                        ),
                    )
                )

        for row, reason in candidates:

            rows.append(
                {
                    "branch":
                        branch,

                    "target_Mach":
                        target_M,

                    "Mach":
                        float(
                            row["Mach"]
                        ),

                    "alpha":
                        float(
                            row["alpha"]
                        ),

                    "C9_cr":
                        float(
                            row["cr"]
                        ),

                    "C9_ci":
                        float(
                            row["ci"]
                        ),

                    "C9_omega_i":
                        float(
                            row.get(
                                "omega_i",
                                np.nan,
                            )
                        ),

                    "preferred_parity":
                        row.get(
                            "preferred_parity",
                            (
                                "odd"
                                if branch == "A"
                                else "even"
                            ),
                        ),

                    "reason":
                        reason,
                }
            )


out = pd.DataFrame(rows)

# A physical point can be selected by several reasons.
# Keep the reasons, but one row per point.

out = (
    out.groupby(
        [
            "branch",
            "Mach",
            "alpha",
        ],
        as_index=False,
    )
    .agg(
        {
            "target_Mach":
                "first",

            "C9_cr":
                "first",

            "C9_ci":
                "first",

            "C9_omega_i":
                "first",

            "preferred_parity":
                "first",

            "reason":
                lambda x:
                "|".join(
                    sorted(
                        set(x)
                    )
                ),
        }
    )
    .sort_values(
        [
            "branch",
            "Mach",
            "alpha",
        ]
    )
    .reset_index(drop=True)
)

out.insert(
    0,
    "calibration_index",
    np.arange(
        len(out),
        dtype=int,
    ),
)

OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

out.to_csv(
    OUT,
    index=False,
)

print(
    "Wrote:",
    OUT,
)

print(
    "Total calibration points:",
    len(out),
)

print()

print(
    out.groupby("branch")
    .size()
)

print()

print(
    out.groupby("branch")[
        ["Mach", "alpha"]
    ]
    .agg(
        ["min", "max"]
    )
)

print()

print(
    out.to_string(
        index=False
    )
)
