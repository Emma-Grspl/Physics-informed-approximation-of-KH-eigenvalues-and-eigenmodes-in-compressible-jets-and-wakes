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
    / "assets"
    / "manifests"
    / "classical_global_v1"
    / "C10E_SPECTRAL_AUDIT_POINTS.csv"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "spectral_audit"
    / "shards"
)

EXTENT = 15.0
MATCHING_Y = 1.0
MAX_STEP = 0.4

RTOL = 1.0e-12
ATOL = 1.0e-14

METHOD = "DOP853"

JET = BickleyJet()


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--chunk-id",
        required=True,
        type=int,
    )

    p.add_argument(
        "--chunk-size",
        default=50,
        type=int,
    )

    return p.parse_args()


def main():

    args = parse_args()

    df = pd.read_csv(
        INPUT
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
            f"Chunk {args.chunk_id} "
            f"starts outside table."
        )

    points = df.iloc[
        start:stop
    ].copy()

    settings = SolverSettings(
        name="C10e_final_audit",
        extent=EXTENT,
        matching_y=MATCHING_Y,
        max_step=MAX_STEP,
        rtol=RTOL,
        atol=ATOL,
    )

    rows = []

    print(
        "=" * 110
    )

    print(
        f"C10e chunk={args.chunk_id} "
        f"rows={start}:{stop} "
        f"n={len(points)}"
    )

    print(
        "=" * 110
    )

    for _, point in points.iterrows():

        idx = int(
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

        cr = float(
            point["cr"]
        )

        ci = float(
            point["ci"]
        )

        c = complex(
            cr,
            ci,
        )

        base = point.to_dict()

        base.update(
            {
                "audit_extent":
                    EXTENT,

                "audit_matching_y":
                    MATCHING_Y,

                "audit_max_step":
                    MAX_STEP,

                "audit_rtol":
                    RTOL,

                "audit_atol":
                    ATOL,

                "audit_method":
                    METHOD,
            }
        )

        try:

            result = matching_residual(
                Mach=Mach,
                alpha=alpha,
                c=c,
                base_flow=JET,
                settings=settings,
                method=METHOD,
            )

            row = {
                **base,

                "audit_success":
                    True,

                "delta_kappa":
                    float(
                        result[
                            "delta_kappa"
                        ]
                    ),

                "delta_q":
                    float(
                        result[
                            "delta_q"
                        ]
                    ),

                "residual_norm":
                    float(
                        result[
                            "residual_norm"
                        ]
                    ),

                "left_nfev":
                    int(
                        result[
                            "left_nfev"
                        ]
                    ),

                "right_nfev":
                    int(
                        result[
                            "right_nfev"
                        ]
                    ),
            }

            print(
                f"{idx:5d} "
                f"{branch} "
                f"M={Mach:.6f} "
                f"a={alpha:.6f} "
                f"|F|={row['residual_norm']:.6e}"
            )

        except Exception as exc:

            traceback.print_exc()

            row = {
                **base,

                "audit_success":
                    False,

                "failure_reason":
                    (
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),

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
            }

            print(
                f"{idx:5d} "
                f"{branch} "
                f"M={Mach:.6f} "
                f"a={alpha:.6f} "
                "ERROR"
            )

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
