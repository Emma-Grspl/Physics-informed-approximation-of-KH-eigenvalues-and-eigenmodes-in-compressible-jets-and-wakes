#!/usr/bin/env python3

from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(".")

SRC = (
    ROOT
    / "results/learning/global_pinn"
    / "C16_v5_full_domain_results"
)

OUT = (
    ROOT
    / "results/learning/global_pinn"
    / "C17_PINN_error_audit"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


def identify_columns(df):

    aliases = {
        "gid": [
            "global_index",
            "gid",
        ],

        "M": [
            "Mach",
            "M",
        ],

        "alpha": [
            "alpha",
        ],

        "cr_ref": [
            "cr_ref",
            "reference_cr",
            "cr_true",
        ],

        "ci_ref": [
            "ci_ref",
            "reference_ci",
            "ci_true",
        ],

        "cr_pred": [
            "cr_pred",
            "pred_cr",
            "nn_cr",
        ],

        "ci_pred": [
            "ci_pred",
            "pred_ci",
            "nn_ci",
        ],

        "cr_err": [
            "cr_abs_error",
            "abs_cr_error",
        ],

        "ci_err": [
            "ci_abs_error",
            "abs_ci_error",
        ],

        "p_err": [
            "p_rel_l2",
            "modal_rel_l2",
        ],

        "overlap": [
            "overlap",
            "modal_overlap",
        ],

        "branch": [
            "branch",
        ],

        "seed": [
            "seed",
        ],
    }

    found = {}

    for key, choices in aliases.items():

        for col in choices:

            if col in df.columns:
                found[key] = col
                break

    return found


candidates = []


for p in sorted(
    SRC.rglob("*.csv")
):

    try:
        df = pd.read_csv(
            p,
            low_memory=False,
        )
    except Exception:
        continue

    cmap = identify_columns(
        df
    )

    # A useful pointwise table must identify
    # configurations and contain some spectral prediction/error.
    useful = (
        "gid" in cmap
        and "M" in cmap
        and "alpha" in cmap
        and (
            "cr_err" in cmap
            or (
                "cr_ref" in cmap
                and "cr_pred" in cmap
            )
        )
    )

    if useful:

        candidates.append(
            (
                p,
                df,
                cmap,
            )
        )


print(
    "POINTWISE CANDIDATES =",
    len(candidates),
)

for p, df, cmap in candidates:

    print()
    print(
        p
    )

    print(
        "n =",
        len(df),
    )

    print(
        "mapping =",
        cmap,
    )


if not candidates:

    print()
    print(
        "NO POINTWISE C16 CSV FOUND."
    )

    print(
        "The C16 auditor computed the metrics "
        "in memory but did not persist a pointwise table."
    )

else:

    frames = []

    for p, df, cmap in candidates:

        x = pd.DataFrame()

        x["source_file"] = str(
            p
        )

        x["global_index"] = (
            df[
                cmap["gid"]
            ].astype(int)
        )

        x["Mach"] = (
            df[
                cmap["M"]
            ].astype(float)
        )

        x["alpha"] = (
            df[
                cmap["alpha"]
            ].astype(float)
        )


        if "branch" in cmap:

            x["branch"] = (
                df[
                    cmap["branch"]
                ].astype(str)
            )

        else:

            m = re.search(
                r'([AB])_N',
                str(p),
            )

            x["branch"] = (
                m.group(1)
                if m
                else "?"
            )


        if "seed" in cmap:

            x["seed"] = (
                df[
                    cmap["seed"]
                ].astype(int)
            )

        else:

            m = re.search(
                r'seed(\d+)',
                str(p),
            )

            x["seed"] = (
                int(
                    m.group(1)
                )
                if m
                else -1
            )


        for target in [
            "cr_ref",
            "ci_ref",
            "cr_pred",
            "ci_pred",
            "p_err",
            "overlap",
        ]:

            if target in cmap:

                x[target] = (
                    df[
                        cmap[target]
                    ].astype(float)
                )


        if "cr_err" in cmap:

            x["cr_abs_error"] = (
                df[
                    cmap["cr_err"]
                ].astype(float)
            )

        elif (
            "cr_ref" in x
            and "cr_pred" in x
        ):

            x["cr_abs_error"] = np.abs(
                x["cr_pred"]
                - x["cr_ref"]
            )


        if "ci_err" in cmap:

            x["ci_abs_error"] = (
                df[
                    cmap["ci_err"]
                ].astype(float)
            )

        elif (
            "ci_ref" in x
            and "ci_pred" in x
        ):

            x["ci_abs_error"] = np.abs(
                x["ci_pred"]
                - x["ci_ref"]
            )


        frames.append(
            x
        )


    allp = pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )

    # Remove duplicated copies of the same
    # branch/seed/configuration if several summary files overlap.
    allp = (
        allp
        .sort_values(
            "source_file"
        )
        .drop_duplicates(
            subset=[
                "branch",
                "seed",
                "global_index",
            ],
            keep="first",
        )
    )


    allp.to_csv(
        OUT
        / "C17A_POINTWISE_AVAILABLE.csv",
        index=False,
    )


    b = (
        allp[
            allp["branch"]
            .astype(str)
            == "B"
        ]
        .copy()
    )


    if len(b):

        worst = (
            b
            .sort_values(
                "cr_abs_error",
                ascending=False,
            )
            .groupby(
                "seed",
                group_keys=False,
            )
            .head(30)
            .sort_values(
                [
                    "seed",
                    "cr_abs_error",
                ],
                ascending=[
                    True,
                    False,
                ],
            )
        )

        worst.to_csv(
            OUT
            / "C17A_B_WORST_CR_BY_SEED.csv",
            index=False,
        )


        print()
        print(
            "=" * 140
        )
        print(
            "TOP 15 B |Δcr| PER SEED"
        )
        print(
            "=" * 140
        )

        cols = [
            c
            for c in [
                "seed",
                "global_index",
                "Mach",
                "alpha",
                "cr_ref",
                "cr_pred",
                "cr_abs_error",
                "ci_ref",
                "ci_pred",
                "ci_abs_error",
                "p_err",
                "overlap",
            ]
            if c in worst.columns
        ]

        print(
            worst[
                cols
            ]
            .groupby(
                "seed",
                group_keys=False,
            )
            .head(15)
            .to_string(
                index=False
            )
        )


        # --------------------------------------------
        # Are the same configurations bad for all seeds?
        # --------------------------------------------

        rank = (
            b
            .sort_values(
                [
                    "seed",
                    "cr_abs_error",
                ],
                ascending=[
                    True,
                    False,
                ],
            )
            .copy()
        )

        rank[
            "cr_error_rank"
        ] = (
            rank
            .groupby(
                "seed"
            )[
                "cr_abs_error"
            ]
            .rank(
                method="first",
                ascending=False,
            )
        )

        top50 = rank[
            rank[
                "cr_error_rank"
            ] <= 50
        ].copy()


        consensus = (
            top50
            .groupby(
                [
                    "global_index",
                    "Mach",
                    "alpha",
                ],
                as_index=False,
            )
            .agg(
                n_seeds_top50=(
                    "seed",
                    "nunique",
                ),

                mean_cr_abs_error=(
                    "cr_abs_error",
                    "mean",
                ),

                max_cr_abs_error=(
                    "cr_abs_error",
                    "max",
                ),
            )
            .sort_values(
                [
                    "n_seeds_top50",
                    "max_cr_abs_error",
                ],
                ascending=[
                    False,
                    False,
                ],
            )
        )

        consensus.to_csv(
            OUT
            / "C17A_B_CR_OUTLIER_CONSENSUS.csv",
            index=False,
        )


        print()
        print(
            "=" * 140
        )
        print(
            "B OUTLIERS SHARED ACROSS SEEDS"
        )
        print(
            "=" * 140
        )

        print(
            consensus
            .head(40)
            .to_string(
                index=False
            )
        )


print()
print(
    "Saved under:",
    OUT,
)
