#!/usr/bin/env python3

from __future__ import annotations

import argparse
import traceback
from pathlib import Path

import pandas as pd

from base_flows.profiles import BickleyJet

from classical_solver.riccati_shooting import (
    SolverSettings,
    matching_residual,
)

from classical_solver.modal_reconstruction import (
    integrate_branch,
    reconstruct_mode,
)

from classical_solver.mode_symmetry import (
    classify_pressure_parity_from_center,
)


ROOT = Path(__file__).resolve().parents[3]

INPUT = (
    ROOT
    / "assets/manifests/classical_global_v1/"
    / "C11D_C1_MISSING_POINTS.csv"
)

OUTDIR = (
    ROOT
    / "results/classical/global_v1/"
    / "central_atlas_recovery/shards"
)

FLOW = BickleyJet()
METHOD = "DOP853"

CERT = 1e-8

S15 = SolverSettings(
    name="C11d_L15_y05_h01",
    extent=15.0,
    matching_y=0.5,
    max_step=0.1,
    rtol=1e-12,
    atol=1e-14,
)

S40 = SolverSettings(
    name="C11d_L40_y05_h01",
    extent=40.0,
    matching_y=0.5,
    max_step=0.1,
    rtol=1e-12,
    atol=1e-14,
)

MODAL = SolverSettings(
    name="C11d_modal",
    extent=15.0,
    matching_y=1.0,
    max_step=0.4,
    rtol=1e-12,
    atol=1e-14,
)


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--task",
        required=True,
        type=int,
    )

    p.add_argument(
        "--chunk-size",
        type=int,
        default=10,
    )

    return p.parse_args()


def residual(Mach, alpha, c, settings):

    r = matching_residual(
        Mach=Mach,
        alpha=alpha,
        c=c,
        base_flow=FLOW,
        settings=settings,
        method=METHOD,
    )

    return (
        float(r["residual_norm"]),
        int(r["left_nfev"])
        + int(r["right_nfev"]),
    )


def parity(Mach, alpha, c):

    left = integrate_branch(
        side="left",
        Mach=Mach,
        alpha=alpha,
        c=c,
        settings=MODAL,
        output_dy=0.04,
        method=METHOD,
        base_flow=FLOW,
    )

    right = integrate_branch(
        side="right",
        Mach=Mach,
        alpha=alpha,
        c=c,
        settings=MODAL,
        output_dy=0.04,
        method=METHOD,
        base_flow=FLOW,
    )

    raw, matching = reconstruct_mode(
        left,
        right,
    )

    d = (
        classify_pressure_parity_from_center(
            raw
        )
    )

    return {
        "preferred_parity":
            str(d["preferred_parity"]),

        "odd_center_error":
            float(d["odd_center_error"]),

        "even_center_error":
            float(d["even_center_error"]),

        "separation_ratio":
            float(d["separation_ratio"]),

        "modal_matching_y1":
            float(
                matching[
                    "complex_gamma_mismatch_at_match"
                ]
            ),
    }


def main():

    args = parse_args()

    df = pd.read_csv(INPUT)

    start = (
        args.task
        * args.chunk_size
    )

    stop = min(
        start + args.chunk_size,
        len(df),
    )

    if start >= len(df):
        raise RuntimeError(
            "Task outside input."
        )

    outputs = []

    for _, row in df.iloc[
        start:stop
    ].iterrows():

        idx = int(
            row["recovery_index"]
        )

        branch = str(
            row["branch"]
        )

        Mach = float(
            row["Mach"]
        )

        alpha = float(
            row["alpha"]
        )

        cr = float(
            row["cr_seed"]
        )

        ci = float(
            row["ci_seed"]
        )

        c = complex(cr, ci)

        expected = (
            "odd"
            if branch == "A"
            else "even"
        )

        print(
            f"[{idx:03d}] "
            f"{branch} "
            f"M={Mach:.2f} "
            f"alpha={alpha:.2f}"
        )

        out = {
            "recovery_index":
                idx,

            "branch":
                branch,

            "Mach":
                Mach,

            "alpha":
                alpha,

            "cr_seed":
                cr,

            "ci_seed":
                ci,

            "seed_source":
                row[
                    "seed_source"
                ],

            "expected_parity":
                expected,

            "success":
                False,
        }

        try:

            r15, n15 = residual(
                Mach,
                alpha,
                c,
                S15,
            )

            r40, n40 = residual(
                Mach,
                alpha,
                c,
                S40,
            )

            pdg = parity(
                Mach,
                alpha,
                c,
            )

            parity_pass = (
                pdg[
                    "preferred_parity"
                ]
                == expected
            )

            # Conservative acceptance:
            # BOTH independent extents must pass.
            certified = (
                r15 <= CERT
                and
                r40 <= CERT
                and
                parity_pass
            )

            out.update(
                {
                    "residual_L15_y05":
                        r15,

                    "residual_L40_y05":
                        r40,

                    "nfev_L15":
                        n15,

                    "nfev_L40":
                        n40,

                    "preferred_parity":
                        pdg[
                            "preferred_parity"
                        ],

                    "odd_center_error":
                        pdg[
                            "odd_center_error"
                        ],

                    "even_center_error":
                        pdg[
                            "even_center_error"
                        ],

                    "parity_separation_ratio":
                        pdg[
                            "separation_ratio"
                        ],

                    "modal_matching_y1":
                        pdg[
                            "modal_matching_y1"
                        ],

                    "L15_pass":
                        r15 <= CERT,

                    "L40_pass":
                        r40 <= CERT,

                    "parity_pass":
                        parity_pass,

                    "certified":
                        certified,

                    "success":
                        True,
                }
            )

        except Exception as exc:

            traceback.print_exc()

            out["exception"] = (
                f"{type(exc).__name__}: "
                f"{exc}"
            )

        outputs.append(out)

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outfile = (
        OUTDIR
        / f"chunk_{args.task:04d}.csv"
    )

    pd.DataFrame(
        outputs
    ).to_csv(
        outfile,
        index=False,
    )

    print(
        "WROTE",
        outfile,
    )


if __name__ == "__main__":
    main()
