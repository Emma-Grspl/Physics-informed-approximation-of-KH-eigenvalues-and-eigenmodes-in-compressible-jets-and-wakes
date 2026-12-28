#!/usr/bin/env python3

from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SHARDS = (
    ROOT
    / "results/classical/global_v1/"
    / "central_atlas_recovery/shards"
)

OUTDIR = (
    ROOT
    / "results/classical/global_v1/"
    / "central_atlas_recovery/analysis"
)


def as_bool(s):

    return (
        s.astype(str)
        .str.lower()
        .eq("true")
    )


def main():

    files = sorted(
        SHARDS.glob(
            "chunk_*.csv"
        )
    )

    print(
        "shards =",
        len(files)
    )

    if len(files) != 47:
        raise RuntimeError(
            f"Expected 47 shards, got {len(files)}."
        )

    df = pd.concat(
        [
            pd.read_csv(p)
            for p in files
        ],
        ignore_index=True,
    )

    df = df.sort_values(
        "recovery_index"
    ).reset_index(
        drop=True
    )

    if len(df) != 462:
        raise RuntimeError(
            f"Expected 462 rows, got {len(df)}."
        )

    if df[
        "recovery_index"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate recovery indices."
        )

    for c in [
        "success",
        "L15_pass",
        "L40_pass",
        "parity_pass",
        "certified",
    ]:

        df[
            c + "_bool"
        ] = as_bool(
            df[c]
        )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTDIR
        / "C11D_RECOVERY_AUDIT_FULL.csv",
        index=False,
    )

    unresolved = df[
        ~df[
            "certified_bool"
        ]
    ].copy()

    unresolved.to_csv(
        OUTDIR
        / "C11D_UNRESOLVED.csv",
        index=False,
    )

    print()
    print("=" * 100)
    print("C11d RECOVERY AUDIT")
    print("=" * 100)

    print(
        "success =",
        int(
            df[
                "success_bool"
            ].sum()
        ),
        "/ 462",
    )

    print(
        "L15 pass =",
        int(
            df[
                "L15_pass_bool"
            ].sum()
        ),
        "/ 462",
    )

    print(
        "L40 pass =",
        int(
            df[
                "L40_pass_bool"
            ].sum()
        ),
        "/ 462",
    )

    print(
        "parity pass =",
        int(
            df[
                "parity_pass_bool"
            ].sum()
        ),
        "/ 462",
    )

    print(
        "CERTIFIED =",
        int(
            df[
                "certified_bool"
            ].sum()
        ),
        "/ 462",
    )

    print()
    print("BY BRANCH")

    summary = (
        df.groupby("branch")
        .agg(
            n=(
                "recovery_index",
                "size",
            ),

            certified=(
                "certified_bool",
                "sum",
            ),

            max_r15=(
                "residual_L15_y05",
                "max",
            ),

            max_r40=(
                "residual_L40_y05",
                "max",
            ),

            median_r15=(
                "residual_L15_y05",
                "median",
            ),

            median_r40=(
                "residual_L40_y05",
                "median",
            ),

            min_parity_separation=(
                "parity_separation_ratio",
                "min",
            ),
        )
        .reset_index()
    )

    print(
        summary.to_string(
            index=False
        )
    )

    summary.to_csv(
        OUTDIR
        / "C11D_SUMMARY.csv",
        index=False,
    )

    print()
    print(
        "UNRESOLVED =",
        len(unresolved)
    )

    if len(unresolved):

        cols = [
            "recovery_index",
            "branch",
            "Mach",
            "alpha",
            "cr_seed",
            "ci_seed",
            "seed_source",
            "residual_L15_y05",
            "residual_L40_y05",
            "preferred_parity",
            "parity_pass",
        ]

        print(
            unresolved[
                cols
            ].to_string(
                index=False
            )
        )

    status = {
        "stage":
            "C11d_c1_recovery_audit",

        "n_points":
            462,

        "n_certified":
            int(
                df[
                    "certified_bool"
                ].sum()
            ),

        "n_unresolved":
            int(
                len(unresolved)
            ),

        "status":
            (
                "PASS"
                if len(unresolved) == 0
                else "UNRESOLVED_REMAIN"
            ),
    }

    (
        OUTDIR
        / "C11D_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print()
    print(
        json.dumps(
            status,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
