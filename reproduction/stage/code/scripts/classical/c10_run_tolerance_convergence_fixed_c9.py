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

from classical_solver.modal_reconstruction import (
    integrate_branch,
    reconstruct_mode,
)

from classical_solver.mode_symmetry import (
    classify_pressure_parity_from_center,
    symmetrize_mode_from_positive_half,
)

from c10_run_box_convergence_fixed_c9 import (
    modal_metrics,
    pressure,
)


ROOT = Path(__file__).resolve().parents[3]

CALIB = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "calibration"
    / "calibration_points.csv"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "convergence"
    / "tolerances"
    / "shards"
)

TOLERANCES = [
    ("tol_1e8",  1.0e-8,  1.0e-10),
    ("tol_1e10", 1.0e-10, 1.0e-12),
    ("tol_1e12", 1.0e-12, 1.0e-14),
]

REFERENCE_NAME = "tol_1e12"

EXTENT = 15.0
MATCHING_Y = 1.0
MAX_STEP = 0.40

OUTPUT_DY = 0.01
METHOD = "DOP853"

JET = BickleyJet()

EXPECTED_PARITY = {
    "A": "odd",
    "B": "even",
}


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--task",
        required=True,
        type=int,
    )

    return p.parse_args()


def reconstruct(
    *,
    branch,
    Mach,
    alpha,
    c,
    name,
    rtol,
    atol,
):

    settings = SolverSettings(
        name=f"C10c_{name}",
        extent=EXTENT,
        matching_y=MATCHING_Y,
        max_step=MAX_STEP,
        rtol=rtol,
        atol=atol,
    )

    residual = matching_residual(
        Mach=Mach,
        alpha=alpha,
        c=c,
        base_flow=JET,
        settings=settings,
        method=METHOD,
    )

    left = integrate_branch(
        side="left",
        Mach=Mach,
        alpha=alpha,
        c=c,
        settings=settings,
        output_dy=OUTPUT_DY,
        method=METHOD,
        base_flow=JET,
    )

    right = integrate_branch(
        side="right",
        Mach=Mach,
        alpha=alpha,
        c=c,
        settings=settings,
        output_dy=OUTPUT_DY,
        method=METHOD,
        base_flow=JET,
    )

    raw, matching = reconstruct_mode(
        left,
        right,
    )

    parity = (
        classify_pressure_parity_from_center(
            raw
        )
    )

    expected = EXPECTED_PARITY[
        branch
    ]

    preferred = str(
        parity.get(
            "preferred_parity",
            "",
        )
    )

    parity_error_key = (
        "odd_center_error"
        if expected == "odd"
        else "even_center_error"
    )

    canonical = (
        symmetrize_mode_from_positive_half(
            raw,
            parity=expected,
        )
    )

    p = pressure(
        canonical
    )

    rec = {
        "tolerance_name":
            name,

        "rtol":
            rtol,

        "atol":
            atol,

        "residual_norm":
            float(
                residual[
                    "residual_norm"
                ]
            ),

        "delta_kappa":
            float(
                residual[
                    "delta_kappa"
                ]
            ),

        "delta_q":
            float(
                residual[
                    "delta_q"
                ]
            ),

        "left_nfev":
            int(
                residual[
                    "left_nfev"
                ]
            ),

        "right_nfev":
            int(
                residual[
                    "right_nfev"
                ]
            ),

        "expected_parity":
            expected,

        "preferred_parity_raw":
            preferred,

        "raw_parity_pass":
            bool(
                preferred == expected
            ),

        "raw_expected_parity_error":
            float(
                parity.get(
                    parity_error_key,
                    np.nan,
                )
            ),

        "raw_parity_separation_ratio":
            float(
                parity.get(
                    "separation_ratio",
                    np.nan,
                )
            ),

        "gamma_mismatch_at_match":
            float(
                matching[
                    "complex_gamma_mismatch_at_match"
                ]
            ),

        "n_mode_points":
            int(
                len(canonical)
            ),

        "boundary_amplitude_diagnostic":
            float(
                max(
                    abs(p[0]),
                    abs(p[-1]),
                )
                /
                max(
                    np.max(
                        np.abs(p)
                    ),
                    1.0e-300,
                )
            ),
    }

    return (
        rec,
        canonical,
    )


def main():

    args = parse_args()

    points = pd.read_csv(
        CALIB
    )

    if not (
        0 <= args.task < len(points)
    ):
        raise RuntimeError(
            "Invalid task index."
        )

    point = points.iloc[
        args.task
    ]

    branch = str(
        point["branch"]
    )

    Mach = float(
        point["Mach"]
    )

    alpha = float(
        point["alpha"]
    )

    C9_cr = float(
        point["C9_cr"]
    )

    C9_ci = float(
        point["C9_ci"]
    )

    c = complex(
        C9_cr,
        C9_ci,
    )

    base = {
        "calibration_index":
            int(
                point[
                    "calibration_index"
                ]
            ),

        "branch":
            branch,

        "Mach":
            Mach,

        "alpha":
            alpha,

        "C9_cr":
            C9_cr,

        "C9_ci":
            C9_ci,

        "reason":
            str(
                point["reason"]
            ),

        "extent":
            EXTENT,

        "matching_y":
            MATCHING_Y,

        "max_step":
            MAX_STEP,

        "output_dy":
            OUTPUT_DY,
    }

    records = {}
    modes = {}

    print("=" * 100)

    print(
        f"C10c | task={args.task} | "
        f"branch={branch} | "
        f"M={Mach:.9g} | "
        f"alpha={alpha:.9g}"
    )

    print("=" * 100)

    for (
        name,
        rtol,
        atol,
    ) in TOLERANCES:

        print()
        print(
            f"[{name}] "
            f"rtol={rtol:.1e} "
            f"atol={atol:.1e}"
        )

        try:

            rec, mode = reconstruct(
                branch=branch,
                Mach=Mach,
                alpha=alpha,
                c=c,
                name=name,
                rtol=rtol,
                atol=atol,
            )

            records[name] = {
                **base,
                **rec,
                "success": True,
            }

            modes[name] = mode

            print(
                "residual =",
                rec[
                    "residual_norm"
                ],
                "| parity =",
                rec[
                    "preferred_parity_raw"
                ],
            )

        except Exception as exc:

            traceback.print_exc()

            records[name] = {
                **base,

                "tolerance_name":
                    name,

                "rtol":
                    rtol,

                "atol":
                    atol,

                "success":
                    False,

                "failure_reason":
                    (
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
            }

            modes[name] = None

    ref = modes[
        REFERENCE_NAME
    ]

    if ref is not None:

        for (
            name,
            _,
            _,
        ) in TOLERANCES:

            mode = modes[name]

            if mode is None:
                continue

            full = modal_metrics(
                mode,
                ref,
                core_limit=None,
            )

            core = modal_metrics(
                mode,
                ref,
                core_limit=10.0,
            )

            for key, value in (
                full.items()
            ):

                records[name][
                    f"full_{key}"
                ] = value

            for key, value in (
                core.items()
            ):

                records[name][
                    f"core_{key}"
                ] = value

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    out = pd.DataFrame(
        [
            records[name]
            for name, _, _ in TOLERANCES
        ]
    )

    outfile = (
        OUTDIR
        / f"task_{args.task:04d}.csv"
    )

    out.to_csv(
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
