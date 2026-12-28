#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SHARDS = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "spectral_refinement"
    / "shards"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "spectral_refinement"
    / "analysis"
)

EXPECTED = 1561

FINAL_TOL = 1e-8
STRICT_TOL = 1e-10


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
        "Shards:",
        len(files),
    )

    df = pd.concat(
        [
            pd.read_csv(p)
            for p in files
        ],
        ignore_index=True,
    )

    df = (
        df.sort_values(
            "refinement_index"
        )
        .reset_index(
            drop=True
        )
    )

    print(
        "Rows:",
        len(df),
    )

    if len(df) != EXPECTED:

        raise RuntimeError(
            f"Expected {EXPECTED} rows, "
            f"got {len(df)}."
        )

    if (
        df[
            "global_index"
        ]
        .duplicated()
        .any()
    ):

        raise RuntimeError(
            "Duplicate global indices."
        )

    certified = as_bool(
        df[
            "final_certified"
        ]
    )

    strict = as_bool(
        df[
            "strict_refined"
        ]
    )

    residual = pd.to_numeric(
        df[
            "residual_refined"
        ],
        errors="coerce",
    )

    correction = pd.to_numeric(
        df[
            "correction_norm"
        ],
        errors="coerce",
    )

    df[
        "final_certified"
    ] = certified

    df[
        "strict_refined"
    ] = strict

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTDIR
        / "C10f_refinement_full.csv",
        index=False,
    )

    unresolved = df[
        ~certified
    ].copy()

    unresolved.to_csv(
        OUTDIR
        / "C10f_unresolved.csv",
        index=False,
    )

    print()
    print(
        "=" * 100
    )
    print(
        "GLOBAL"
    )
    print(
        "=" * 100
    )

    print(
        "certified =",
        int(
            certified.sum()
        ),
        "/",
        len(df),
    )

    print(
        "strict <=1e-10 =",
        int(
            strict.sum()
        ),
        "/",
        len(df),
    )

    print(
        "unresolved =",
        len(unresolved),
    )

    if certified.any():

        good_res = residual[
            certified
        ]

        good_dc = correction[
            certified
        ]

        print(
            "max final residual =",
            float(
                good_res.max()
            ),
        )

        print(
            "median final residual =",
            float(
                good_res.median()
            ),
        )

        print(
            "max correction =",
            float(
                good_dc.max()
            ),
        )

        print(
            "median correction =",
            float(
                good_dc.median()
            ),
        )

        print(
            "correction p95 =",
            float(
                good_dc.quantile(
                    0.95
                )
            ),
        )

        print(
            "correction p99 =",
            float(
                good_dc.quantile(
                    0.99
                )
            ),
        )

    print()
    print(
        "=" * 100
    )
    print(
        "BY BRANCH"
    )
    print(
        "=" * 100
    )

    branch_summary = (
        df.groupby(
            "branch"
        )
        .agg(
            n_points=(
                "global_index",
                "size",
            ),

            n_certified=(
                "final_certified",
                "sum",
            ),

            n_strict=(
                "strict_refined",
                "sum",
            ),

            max_residual=(
                "residual_refined",
                "max",
            ),

            max_correction=(
                "correction_norm",
                "max",
            ),

            median_correction=(
                "correction_norm",
                "median",
            ),
        )
        .reset_index()
    )

    print(
        branch_summary.to_string(
            index=False
        )
    )

    branch_summary.to_csv(
        OUTDIR
        / "C10f_summary_by_branch.csv",
        index=False,
    )

    if "source_family" in df.columns:

        print()
        print(
            "=" * 100
        )
        print(
            "BY SOURCE"
        )
        print(
            "=" * 100
        )

        source_summary = (
            df.groupby(
                [
                    "branch",
                    "source_family",
                ]
            )
            .agg(
                n_points=(
                    "global_index",
                    "size",
                ),

                n_certified=(
                    "final_certified",
                    "sum",
                ),

                n_strict=(
                    "strict_refined",
                    "sum",
                ),

                max_residual=(
                    "residual_refined",
                    "max",
                ),

                max_correction=(
                    "correction_norm",
                    "max",
                ),
            )
            .reset_index()
        )

        print(
            source_summary.to_string(
                index=False
            )
        )

        source_summary.to_csv(
            OUTDIR
            / "C10f_summary_by_source.csv",
            index=False,
        )

    print()
    print(
        "=" * 100
    )
    print(
        "ATTEMPT USAGE"
    )
    print(
        "=" * 100
    )

    attempt_summary = (
        df.groupby(
            "attempt",
            dropna=False,
        )
        .size()
        .rename(
            "count"
        )
        .reset_index()
    )

    print(
        attempt_summary.to_string(
            index=False
        )
    )

    attempt_summary.to_csv(
        OUTDIR
        / "C10f_attempt_usage.csv",
        index=False,
    )

    print()
    print(
        "=" * 100
    )
    print(
        "LARGEST CORRECTIONS"
    )
    print(
        "=" * 100
    )

    cols = [
        "global_index",
        "branch",
        "Mach",
        "alpha",
        "source_family",
        "cr",
        "ci",
        "cr_refined",
        "ci_refined",
        "correction_norm",
        "residual_C9",
        "residual_refined",
        "attempt",
        "preferred_parity",
        "final_certified",
    ]

    cols = [
        c
        for c in cols
        if c in df.columns
    ]

    print(
        df.sort_values(
            "correction_norm",
            ascending=False,
        )[
            cols
        ]
        .head(30)
        .to_string(
            index=False
        )
    )

    status = {
        "stage":
            "C10f_spectral_refinement",

        "n_candidates":
            len(df),

        "target_residual":
            STRICT_TOL,

        "final_certification_residual":
            FINAL_TOL,

        "n_certified":
            int(
                certified.sum()
            ),

        "n_strict":
            int(
                strict.sum()
            ),

        "n_unresolved":
            int(
                (~certified).sum()
            ),

        "status":
            (
                "PASS"
                if certified.all()
                else
                "UNRESOLVED_POINTS_REMAIN"
            ),
    }

    (
        OUTDIR
        / "C10F_STATUS.json"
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
