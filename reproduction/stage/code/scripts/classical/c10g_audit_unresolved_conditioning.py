#!/usr/bin/env python3

from __future__ import annotations

import argparse
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from base_flows.profiles import BickleyJet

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
    / "spectral_refinement"
    / "analysis"
    / "C10f_unresolved.csv"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "spectral_conditioning"
    / "shards"
)

RTOL = 1.0e-12
ATOL = 1.0e-14
METHOD = "DOP853"

JET = BickleyJet()


# First four isolate max_step.
# Next two isolate matching point at L=15.
# Last three reproduce the historical strict L=40 family.
CASES = [
    {
        "name": "L15_y1_h04",
        "extent": 15.0,
        "matching_y": 1.0,
        "max_step": 0.40,
    },
    {
        "name": "L15_y1_h02",
        "extent": 15.0,
        "matching_y": 1.0,
        "max_step": 0.20,
    },
    {
        "name": "L15_y1_h01",
        "extent": 15.0,
        "matching_y": 1.0,
        "max_step": 0.10,
    },
    {
        "name": "L15_y1_h005",
        "extent": 15.0,
        "matching_y": 1.0,
        "max_step": 0.05,
    },
    {
        "name": "L15_y15_h01",
        "extent": 15.0,
        "matching_y": 1.5,
        "max_step": 0.10,
    },
    {
        "name": "L15_y05_h01",
        "extent": 15.0,
        "matching_y": 0.5,
        "max_step": 0.10,
    },
    {
        "name": "L40_y15_h01",
        "extent": 40.0,
        "matching_y": 1.5,
        "max_step": 0.10,
    },
    {
        "name": "L40_y1_h01",
        "extent": 40.0,
        "matching_y": 1.0,
        "max_step": 0.10,
    },
    {
        "name": "L40_y05_h01",
        "extent": 40.0,
        "matching_y": 0.5,
        "max_step": 0.10,
    },
]


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--chunk-id",
        required=True,
        type=int,
    )

    p.add_argument(
        "--chunk-size",
        default=5,
        type=int,
    )

    return p.parse_args()


def candidate_root(point):

    cr_refined = pd.to_numeric(
        pd.Series(
            [point.get("cr_refined", np.nan)]
        ),
        errors="coerce",
    ).iloc[0]

    ci_refined = pd.to_numeric(
        pd.Series(
            [point.get("ci_refined", np.nan)]
        ),
        errors="coerce",
    ).iloc[0]

    if (
        np.isfinite(cr_refined)
        and np.isfinite(ci_refined)
    ):

        return (
            float(cr_refined),
            float(ci_refined),
            "C10f_candidate",
        )

    return (
        float(point["cr"]),
        float(point["ci"]),
        "C9",
    )


def main():

    args = parse_args()

    df = pd.read_csv(
        INPUT
    )

    if len(df) != 130:

        raise RuntimeError(
            f"Expected 130 unresolved points, got {len(df)}."
        )

    start = (
        args.chunk_id
        * args.chunk_size
    )

    stop = min(
        start + args.chunk_size,
        len(df),
    )

    if start >= len(df):

        raise RuntimeError(
            "Chunk starts outside unresolved table."
        )

    local = df.iloc[
        start:stop
    ]

    rows = []

    print("=" * 110)

    print(
        f"C10g chunk={args.chunk_id} "
        f"rows={start}:{stop} "
        f"n_points={len(local)}"
    )

    print("=" * 110)

    for _, point in local.iterrows():

        global_index = int(
            point["global_index"]
        )

        branch = str(
            point["branch"]
        )

        Mach = float(
            point["Mach"]
        )

        alpha = float(
            point["alpha"]
        )

        cr, ci, root_source = (
            candidate_root(
                point
            )
        )

        c = complex(
            cr,
            ci,
        )

        print()
        print(
            f"index={global_index} "
            f"branch={branch} "
            f"M={Mach:.6f} "
            f"alpha={alpha:.6f} "
            f"c=({cr:.12e},{ci:.12e}) "
            f"source={root_source}"
        )

        for spec in CASES:

            settings = SolverSettings(
                name=spec["name"],
                extent=spec["extent"],
                matching_y=spec[
                    "matching_y"
                ],
                max_step=spec[
                    "max_step"
                ],
                rtol=RTOL,
                atol=ATOL,
            )

            base = {
                "global_index":
                    global_index,

                "branch":
                    branch,

                "Mach":
                    Mach,

                "alpha":
                    alpha,

                "source_family":
                    point.get(
                        "source_family",
                        "",
                    ),

                "cr_C9":
                    float(
                        point["cr"]
                    ),

                "ci_C9":
                    float(
                        point["ci"]
                    ),

                "cr_candidate":
                    cr,

                "ci_candidate":
                    ci,

                "candidate_source":
                    root_source,

                "C10f_residual":
                    float(
                        point[
                            "residual_refined"
                        ]
                    ),

                "setting":
                    spec["name"],

                "extent":
                    spec["extent"],

                "matching_y":
                    spec[
                        "matching_y"
                    ],

                "max_step":
                    spec[
                        "max_step"
                    ],

                "rtol":
                    RTOL,

                "atol":
                    ATOL,
            }

            try:

                r = matching_residual(
                    Mach=Mach,
                    alpha=alpha,
                    c=c,
                    base_flow=JET,
                    settings=settings,
                    method=METHOD,
                )

                row = {
                    **base,

                    "success":
                        True,

                    "delta_kappa":
                        float(
                            r[
                                "delta_kappa"
                            ]
                        ),

                    "delta_q":
                        float(
                            r[
                                "delta_q"
                            ]
                        ),

                    "residual_norm":
                        float(
                            r[
                                "residual_norm"
                            ]
                        ),

                    "left_nfev":
                        int(
                            r[
                                "left_nfev"
                            ]
                        ),

                    "right_nfev":
                        int(
                            r[
                                "right_nfev"
                            ]
                        ),
                }

                print(
                    f"  {spec['name']:14s} "
                    f"|F|="
                    f"{row['residual_norm']:.6e}"
                )

            except Exception as exc:

                traceback.print_exc()

                row = {
                    **base,

                    "success":
                        False,

                    "delta_kappa":
                        np.nan,

                    "delta_q":
                        np.nan,

                    "residual_norm":
                        np.nan,

                    "left_nfev":
                        np.nan,

                    "right_nfev":
                        np.nan,

                    "failure_reason":
                        (
                            f"{type(exc).__name__}: "
                            f"{exc}"
                        ),
                }

            rows.append(
                row
            )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outfile = (
        OUTDIR
        / f"chunk_{args.chunk_id:04d}.csv"
    )

    pd.DataFrame(
        rows
    ).to_csv(
        outfile,
        index=False,
    )

    print()
    print(
        "Wrote:",
        outfile,
    )


if __name__ == "__main__":
    main()
