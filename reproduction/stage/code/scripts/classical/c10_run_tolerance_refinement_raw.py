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
    / "tolerance_refinement"
    / "shards"
)

CASES = [
    ("tol_1e8",  1e-8,  1e-10),
    ("tol_1e10", 1e-10, 1e-12),
    ("tol_1e11", 1e-11, 1e-13),
    ("tol_1e12", 1e-12, 1e-14),
]

REFERENCE = "tol_1e12"

EXTENT = 15.0
MATCHING_Y = 1.0
MAX_STEP = 0.4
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


def run_case(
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
        name=f"C10c2_{name}",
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

    parity = classify_pressure_parity_from_center(
        raw
    )

    expected = EXPECTED_PARITY[
        branch
    ]

    error_key = (
        "odd_center_error"
        if expected == "odd"
        else "even_center_error"
    )

    canonical = symmetrize_mode_from_positive_half(
        raw,
        parity=expected,
    )

    record = {
        "tolerance_name":
            name,

        "rtol":
            rtol,

        "atol":
            atol,

        "residual_delta_kappa":
            float(
                residual["delta_kappa"]
            ),

        "residual_delta_q":
            float(
                residual["delta_q"]
            ),

        "residual_norm":
            float(
                residual["residual_norm"]
            ),

        "left_nfev":
            int(
                residual["left_nfev"]
            ),

        "right_nfev":
            int(
                residual["right_nfev"]
            ),

        "expected_parity":
            expected,

        "preferred_parity_raw":
            str(
                parity.get(
                    "preferred_parity",
                    "",
                )
            ),

        "raw_parity_pass":
            bool(
                parity.get(
                    "preferred_parity",
                    "",
                )
                == expected
            ),

        "raw_expected_parity_error":
            float(
                parity.get(
                    error_key,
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
    }

    return (
        record,
        raw,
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
                point["calibration_index"]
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

        "max_step":
            MAX_STEP,

        "output_dy":
            OUTPUT_DY,
    }

    records = {}
    raw_modes = {}
    canonical_modes = {}

    print("=" * 100)

    print(
        f"C10c2 | task={args.task} | "
        f"branch={branch} | "
        f"M={Mach:.9g} | "
        f"alpha={alpha:.9g}"
    )

    print("=" * 100)

    for (
        name,
        rtol,
        atol,
    ) in CASES:

        print()
        print(
            name,
            rtol,
            atol,
        )

        try:

            rec, raw, canonical = run_case(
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

            raw_modes[name] = raw
            canonical_modes[name] = canonical

            print(
                "residual=",
                rec["residual_norm"],
                "raw parity error=",
                rec[
                    "raw_expected_parity_error"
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

            raw_modes[name] = None
            canonical_modes[name] = None

    ref_raw = raw_modes[
        REFERENCE
    ]

    ref_can = canonical_modes[
        REFERENCE
    ]

    ref_rec = records[
        REFERENCE
    ]

    for (
        name,
        _,
        _,
    ) in CASES:

        rec = records[name]

        if (
            not rec.get(
                "success",
                False,
            )
            or ref_raw is None
            or ref_can is None
        ):
            continue

        raw_full = modal_metrics(
            raw_modes[name],
            ref_raw,
            core_limit=None,
        )

        raw_core = modal_metrics(
            raw_modes[name],
            ref_raw,
            core_limit=10.0,
        )

        can_full = modal_metrics(
            canonical_modes[name],
            ref_can,
            core_limit=None,
        )

        can_core = modal_metrics(
            canonical_modes[name],
            ref_can,
            core_limit=10.0,
        )

        for key, value in raw_full.items():

            rec[
                f"raw_full_{key}"
            ] = value

        for key, value in raw_core.items():

            rec[
                f"raw_core_{key}"
            ] = value

        for key, value in can_full.items():

            rec[
                f"canonical_full_{key}"
            ] = value

        for key, value in can_core.items():

            rec[
                f"canonical_core_{key}"
            ] = value

        dk = (
            rec[
                "residual_delta_kappa"
            ]
            - ref_rec[
                "residual_delta_kappa"
            ]
        )

        dq = (
            rec[
                "residual_delta_q"
            ]
            - ref_rec[
                "residual_delta_q"
            ]
        )

        rec[
            "residual_vector_drift_ref"
        ] = float(
            np.hypot(
                dk,
                dq,
            )
        )

        rec[
            "parity_error_delta_ref"
        ] = float(
            abs(
                rec[
                    "raw_expected_parity_error"
                ]
                - ref_rec[
                    "raw_expected_parity_error"
                ]
            )
        )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outfile = (
        OUTDIR
        / f"task_{args.task:04d}.csv"
    )

    pd.DataFrame(
        [
            records[name]
            for name, _, _ in CASES
        ]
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
