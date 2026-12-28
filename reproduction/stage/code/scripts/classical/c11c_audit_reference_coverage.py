#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

REF = (
    ROOT
    / "classical_ref/spectral/C10/"
    / "reference_jet_all_full.csv"
)

OUTDIR = (
    ROOT
    / "results/classical/global_v1/"
    / "modal_production/analysis"
)

ALPHA_GAP_THRESHOLD = 0.05 + 1e-12


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(REF)

    gaps = []
    line_summary = []

    for (branch, Mach), g in df.groupby(
        ["branch", "Mach"],
        sort=True,
    ):

        g = (
            g.sort_values("alpha")
            .reset_index(drop=True)
        )

        alpha = g["alpha"].to_numpy(
            dtype=float
        )

        if len(alpha) < 2:
            continue

        da = np.diff(alpha)

        imax = int(
            np.argmax(da)
        )

        line_summary.append(
            {
                "branch": branch,
                "Mach": float(Mach),
                "n_alpha": len(alpha),
                "alpha_min": float(alpha.min()),
                "alpha_max": float(alpha.max()),
                "median_dalpha": float(
                    np.median(da)
                ),
                "max_dalpha": float(
                    da[imax]
                ),
                "max_gap_left": float(
                    alpha[imax]
                ),
                "max_gap_right": float(
                    alpha[imax + 1]
                ),
            }
        )

        for i, delta in enumerate(da):

            if delta <= ALPHA_GAP_THRESHOLD:
                continue

            left = g.iloc[i]
            right = g.iloc[i + 1]

            # Diagnostic only: how many 0.01-grid points
            # would lie strictly inside this interval?
            n_missing_001 = max(
                0,
                int(
                    round(
                        (
                            float(right["alpha"])
                            - float(left["alpha"])
                        )
                        / 0.01
                    )
                )
                - 1,
            )

            gaps.append(
                {
                    "branch":
                        branch,

                    "Mach":
                        float(Mach),

                    "alpha_left":
                        float(
                            left["alpha"]
                        ),

                    "alpha_right":
                        float(
                            right["alpha"]
                        ),

                    "gap":
                        float(delta),

                    "global_index_left":
                        int(
                            left["global_index"]
                        ),

                    "global_index_right":
                        int(
                            right["global_index"]
                        ),

                    "cr_left":
                        float(
                            left["cr_final"]
                        ),

                    "ci_left":
                        float(
                            left["ci_final"]
                        ),

                    "cr_right":
                        float(
                            right["cr_final"]
                        ),

                    "ci_right":
                        float(
                            right["ci_final"]
                        ),

                    "n_missing_if_dalpha_0p01":
                        n_missing_001,
                }
            )

    gaps = pd.DataFrame(gaps)

    lines = pd.DataFrame(
        line_summary
    )

    gaps.to_csv(
        OUTDIR
        / "C11C_ALPHA_GAPS.csv",
        index=False,
    )

    lines.to_csv(
        OUTDIR
        / "C11C_ALPHA_LINE_SUMMARY.csv",
        index=False,
    )

    print("=" * 110)
    print("C11c — REFERENCE COVERAGE AUDIT")
    print("=" * 110)

    print()
    print("TOTAL ROOTS =", len(df))
    print("A =", (df["branch"] == "A").sum())
    print("B =", (df["branch"] == "B").sum())

    print()
    print("LARGE ALPHA GAPS >", ALPHA_GAP_THRESHOLD)

    if len(gaps):

        print(
            gaps[
                [
                    "branch",
                    "Mach",
                    "alpha_left",
                    "alpha_right",
                    "gap",
                    "n_missing_if_dalpha_0p01",
                ]
            ].to_string(index=False)
        )

    else:

        print("NONE")

    print()
    print("N LARGE GAPS =", len(gaps))

    if len(gaps):

        print()
        print("BY BRANCH")

        print(
            gaps.groupby("branch")
            .agg(
                n_gaps=("gap", "size"),
                min_left=("alpha_left", "min"),
                max_right=("alpha_right", "max"),
                max_gap=("gap", "max"),
                estimated_missing_001=(
                    "n_missing_if_dalpha_0p01",
                    "sum",
                ),
            )
            .to_string()
        )

        print()
        print("UNIQUE GAP INTERVALS")

        print(
            gaps.groupby(
                [
                    "branch",
                    "alpha_left",
                    "alpha_right",
                ]
            )
            .agg(
                n_Mach=("Mach", "size"),
                Mach_min=("Mach", "min"),
                Mach_max=("Mach", "max"),
            )
            .reset_index()
            .to_string(index=False)
        )

    status = {
        "stage":
            "C11c_reference_coverage",

        "n_roots":
            int(len(df)),

        "n_large_alpha_gaps":
            int(len(gaps)),

        "max_alpha_gap":
            (
                float(gaps["gap"].max())
                if len(gaps)
                else 0.0
            ),

        "status":
            (
                "GAPS_PRESENT"
                if len(gaps)
                else "PASS"
            ),
    }

    (
        OUTDIR
        / "C11C_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print()
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
