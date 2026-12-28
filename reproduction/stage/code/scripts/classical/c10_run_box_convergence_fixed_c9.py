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
    / "box_fixed_c9"
    / "shards"
)

BOXES = [
    15.0,
    20.0,
    30.0,
    40.0,
    60.0,
]

REFERENCE_BOX = 60.0

MATCHING_Y = 1.0
MAX_STEP = 0.10

RTOL = 1.0e-12
ATOL = 1.0e-14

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


def pressure(frame):

    return (
        frame[
            "p_real"
        ].to_numpy(dtype=float)
        +
        1j
        * frame[
            "p_imag"
        ].to_numpy(dtype=float)
    )


def interp_complex(
    xnew,
    x,
    z,
):

    return (
        np.interp(
            xnew,
            x,
            z.real,
        )
        +
        1j
        * np.interp(
            xnew,
            x,
            z.imag,
        )
    )


def modal_metrics(
    test,
    ref,
    *,
    core_limit=None,
):

    yt = test[
        "y"
    ].to_numpy(dtype=float)

    pt = pressure(test)

    yr = ref[
        "y"
    ].to_numpy(dtype=float)

    pr = pressure(ref)

    lo = max(
        float(yt.min()),
        float(yr.min()),
    )

    hi = min(
        float(yt.max()),
        float(yr.max()),
    )

    if core_limit is not None:

        lo = max(
            lo,
            -float(core_limit),
        )

        hi = min(
            hi,
            float(core_limit),
        )

    mask = (
        (yt >= lo - 1e-12)
        &
        (yt <= hi + 1e-12)
    )

    y = yt[mask]
    p = pt[mask]

    q = interp_complex(
        y,
        yr,
        pr,
    )

    nt = np.sqrt(
        np.trapz(
            np.abs(p) ** 2,
            y,
        )
    )

    nr = np.sqrt(
        np.trapz(
            np.abs(q) ** 2,
            y,
        )
    )

    inner = np.trapz(
        np.conj(p) * q,
        y,
    )

    overlap = float(
        abs(inner)
        / (nt * nr)
    )

    if abs(inner) > 0:

        phase = (
            inner
            / abs(inner)
        )

    else:

        phase = (
            1.0 + 0.0j
        )

    p_aligned = (
        phase * p
    )

    rel_l2 = float(
        np.sqrt(
            np.trapz(
                np.abs(
                    p_aligned - q
                ) ** 2,
                y,
            )
        )
        / nr
    )

    return {
        "modal_overlap":
            overlap,

        "one_minus_overlap":
            float(
                max(
                    0.0,
                    1.0 - overlap,
                )
            ),

        "aligned_modal_rel_l2":
            rel_l2,

        "compare_y_min":
            float(y.min()),

        "compare_y_max":
            float(y.max()),

        "n_compare":
            int(len(y)),
    }


def reconstruct_at_extent(
    *,
    branch,
    Mach,
    alpha,
    c,
    extent,
):

    settings = SolverSettings(
        name=(
            f"C10a2_L{extent:g}"
        ),
        extent=float(extent),
        matching_y=MATCHING_Y,
        max_step=MAX_STEP,
        rtol=RTOL,
        atol=ATOL,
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

    raw, matching = (
        reconstruct_mode(
            left,
            right,
        )
    )

    parity = (
        classify_pressure_parity_from_center(
            raw
        )
    )

    expected = (
        EXPECTED_PARITY[
            branch
        ]
    )

    canonical = (
        symmetrize_mode_from_positive_half(
            raw,
            parity=expected,
        )
    )

    preferred = str(
        parity.get(
            "preferred_parity",
            "",
        )
    )

    expected_error_key = (
        "odd_center_error"
        if expected == "odd"
        else "even_center_error"
    )

    record = {
        "extent":
            float(extent),

        "residual_delta_kappa":
            float(
                residual[
                    "delta_kappa"
                ]
            ),

        "residual_delta_q":
            float(
                residual[
                    "delta_q"
                ]
            ),

        "residual_norm":
            float(
                residual[
                    "residual_norm"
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

        "preferred_parity_raw":
            preferred,

        "expected_parity":
            expected,

        "raw_parity_pass":
            bool(
                preferred == expected
            ),

        "raw_expected_parity_error":
            float(
                parity.get(
                    expected_error_key,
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
    }

    p = pressure(
        canonical
    )

    record[
        "boundary_amplitude_diagnostic"
    ] = float(
        max(
            abs(p[0]),
            abs(p[-1]),
        )
        /
        max(
            np.max(
                np.abs(p)
            ),
            1e-300,
        )
    )

    return (
        record,
        canonical,
    )


def main():

    args = parse_args()

    points = pd.read_csv(
        CALIB
    )

    if (
        args.task < 0
        or args.task >= len(points)
    ):

        raise RuntimeError(
            "Invalid task index."
        )

    row = points.iloc[
        args.task
    ]

    branch = str(
        row["branch"]
    )

    Mach = float(
        row["Mach"]
    )

    alpha = float(
        row["alpha"]
    )

    C9_cr = float(
        row["C9_cr"]
    )

    C9_ci = float(
        row["C9_ci"]
    )

    c = complex(
        C9_cr,
        C9_ci,
    )

    base = {
        "calibration_index":
            int(
                row[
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
                row["reason"]
            ),

        "matching_y":
            MATCHING_Y,

        "max_step":
            MAX_STEP,

        "rtol":
            RTOL,

        "atol":
            ATOL,

        "output_dy":
            OUTPUT_DY,

        "method":
            METHOD,
    }

    records = {}
    modes = {}

    print(
        "=" * 100
    )

    print(
        f"C10a2 | task={args.task} | "
        f"{branch=} | "
        f"M={Mach:.9g} | "
        f"alpha={alpha:.9g}"
    )

    print(
        "=" * 100
    )

    for L in BOXES:

        print()
        print(
            f"[L={L:g}]"
        )

        try:

            rec, mode = (
                reconstruct_at_extent(
                    branch=branch,
                    Mach=Mach,
                    alpha=alpha,
                    c=c,
                    extent=L,
                )
            )

            records[L] = {
                **base,
                **rec,
                "success": True,
            }

            modes[L] = mode

            print(
                "residual =",
                rec["residual_norm"],
                "| parity =",
                rec[
                    "preferred_parity_raw"
                ],
                "| error =",
                rec[
                    "raw_expected_parity_error"
                ],
            )

        except Exception as exc:

            traceback.print_exc()

            records[L] = {
                **base,

                "extent":
                    L,

                "success":
                    False,

                "failure_reason":
                    (
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
            }

            modes[L] = None

    ref = modes[
        REFERENCE_BOX
    ]

    if ref is not None:

        for L in BOXES:

            if modes[L] is None:
                continue

            full = modal_metrics(
                modes[L],
                ref,
                core_limit=None,
            )

            core = modal_metrics(
                modes[L],
                ref,
                core_limit=10.0,
            )

            for key, value in full.items():

                records[L][
                    f"full_{key}"
                ] = value

            for key, value in core.items():

                records[L][
                    f"core_{key}"
                ] = value

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    out = pd.DataFrame(
        [
            records[L]
            for L in BOXES
        ]
    )

    outfile = (
        OUTDIR
        / (
            f"task_{args.task:04d}.csv"
        )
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
