#!/usr/bin/env python3

from __future__ import annotations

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
    / "spectral_audit"
    / "shards"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "spectral_audit"
    / "analysis"
)

EXPECTED_ROWS = 8750
EXPECTED_CHUNKS = 175

CERTIFICATION_RESIDUAL = 1.0e-8


def main():

    files = sorted(
        SHARDS.glob(
            "chunk_*.csv"
        )
    )

    print(
        "Shards:",
        len(files),
        "/",
        EXPECTED_CHUNKS,
    )

    if len(files) != EXPECTED_CHUNKS:

        raise RuntimeError(
            "Incomplete C10e shard set."
        )

    df = pd.concat(
        [
            pd.read_csv(p)
            for p in files
        ],
        ignore_index=True,
    )

    df = df.sort_values(
        "global_index"
    ).reset_index(
        drop=True
    )

    print(
        "Rows:",
        len(df),
        "/",
        EXPECTED_ROWS,
    )

    if len(df) != EXPECTED_ROWS:

        raise RuntimeError(
            "Unexpected C10e row count."
        )

    if (
        df["global_index"]
        .duplicated()
        .any()
    ):

        raise RuntimeError(
            "Duplicate global_index values."
        )

    success = (
        df["audit_success"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    residual = pd.to_numeric(
        df["residual_norm"],
        errors="coerce",
    )

    df["direct_certified"] = (
        success
        &
        np.isfinite(
            residual
        )
        &
        (
            residual
            <= CERTIFICATION_RESIDUAL
        )
    )

    df[
        "needs_refinement"
    ] = ~df[
        "direct_certified"
    ]

    bins = [
        -np.inf,
        1e-12,
        1e-10,
        1e-9,
        1e-8,
        1e-7,
        1e-6,
        1e-5,
        1e-4,
        1e-3,
        np.inf,
    ]

    labels = [
        "<=1e-12",
        "1e-12..1e-10",
        "1e-10..1e-9",
        "1e-9..1e-8",
        "1e-8..1e-7",
        "1e-7..1e-6",
        "1e-6..1e-5",
        "1e-5..1e-4",
        "1e-4..1e-3",
        ">1e-3",
    ]

    df[
        "residual_bin"
    ] = pd.cut(
        residual,
        bins=bins,
        labels=labels,
    )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTDIR
        / "C10e_spectral_audit_full.csv",
        index=False,
    )

    bad = df[
        df[
            "needs_refinement"
        ]
    ].copy()

    bad.to_csv(
        OUTDIR
        / "C10e_points_to_refine.csv",
        index=False,
    )

    worst = (
        df.sort_values(
            "residual_norm",
            ascending=False,
            na_position="first",
        )
        .head(200)
    )

    worst.to_csv(
        OUTDIR
        / "C10e_worst_200.csv",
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
        "audit success       =",
        int(success.sum()),
        "/",
        len(df),
    )

    print(
        "direct certified    =",
        int(
            df[
                "direct_certified"
            ].sum()
        ),
        "/",
        len(df),
    )

    print(
        "needs refinement    =",
        int(
            df[
                "needs_refinement"
            ].sum()
        ),
    )

    print(
        "max residual        =",
        float(
            residual.max()
        ),
    )

    print(
        "median residual     =",
        float(
            residual.median()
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

    summary = (
        df.groupby(
            "branch",
            observed=False,
        )
        .agg(
            n_points=(
                "global_index",
                "size",
            ),

            n_certified=(
                "direct_certified",
                "sum",
            ),

            n_refine=(
                "needs_refinement",
                "sum",
            ),

            median_residual=(
                "residual_norm",
                "median",
            ),

            max_residual=(
                "residual_norm",
                "max",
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
        / "C10e_summary_by_branch.csv",
        index=False,
    )

    print()
    print(
        "=" * 100
    )
    print(
        "RESIDUAL HISTOGRAM"
    )
    print(
        "=" * 100
    )

    hist = (
        df.groupby(
            [
                "branch",
                "residual_bin",
            ],
            observed=False,
        )
        .size()
        .rename("count")
        .reset_index()
    )

    print(
        hist.to_string(
            index=False
        )
    )

    hist.to_csv(
        OUTDIR
        / "C10e_residual_histogram.csv",
        index=False,
    )

    if "source_family" in df.columns:

        print()
        print(
            "=" * 100
        )
        print(
            "BY SOURCE FAMILY"
        )
        print(
            "=" * 100
        )

        source_summary = (
            df.groupby(
                [
                    "branch",
                    "source_family",
                ],
                observed=False,
            )
            .agg(
                n_points=(
                    "global_index",
                    "size",
                ),

                n_refine=(
                    "needs_refinement",
                    "sum",
                ),

                median_residual=(
                    "residual_norm",
                    "median",
                ),

                max_residual=(
                    "residual_norm",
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
            / "C10e_summary_by_source.csv",
            index=False,
        )

    status = {
        "stage":
            "C10e_global_C9_spectral_audit",

        "n_points":
            int(
                len(df)
            ),

        "n_audit_success":
            int(
                success.sum()
            ),

        "direct_certification_residual":
            CERTIFICATION_RESIDUAL,

        "n_direct_certified":
            int(
                df[
                    "direct_certified"
                ].sum()
            ),

        "n_needs_refinement":
            int(
                df[
                    "needs_refinement"
                ].sum()
            ),

        "max_residual":
            float(
                residual.max()
            ),

        "status":
            (
                "AUDIT_COMPLETE"
                if success.all()
                else
                "AUDIT_HAS_FAILURES"
            ),
    }

    (
        OUTDIR
        / "C10E_STATUS.json"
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
