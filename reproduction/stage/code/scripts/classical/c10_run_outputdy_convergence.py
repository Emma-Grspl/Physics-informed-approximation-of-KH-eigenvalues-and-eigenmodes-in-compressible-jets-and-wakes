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
    / "output_dy"
    / "shards"
)

OUTPUT_DYS = [
    0.04,
    0.02,
    0.01,
    0.005,
]

REFERENCE_DY = 0.005

EXTENT = 15.0
MATCHING_Y = 1.0
MAX_STEP = 0.4

RTOL = 1e-12
ATOL = 1e-14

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


def complex_column(
    frame,
    real_name,
    imag_name,
):

    return (
        frame[real_name].to_numpy(
            dtype=float
        )
        +
        1j
        * frame[imag_name].to_numpy(
            dtype=float
        )
    )


def interp_complex(
    x_new,
    x,
    z,
):

    return (
        np.interp(
            x_new,
            x,
            z.real,
        )
        +
        1j
        * np.interp(
            x_new,
            x,
            z.imag,
        )
    )


def norm_l2(
    z,
    y,
):

    return float(
        np.sqrt(
            np.trapz(
                np.abs(z) ** 2,
                y,
            )
        )
    )


def mode_metrics(
    test,
    ref,
    *,
    core_limit=None,
):

    yt = test[
        "y"
    ].to_numpy(
        dtype=float
    )

    yr = ref[
        "y"
    ].to_numpy(
        dtype=float
    )

    pt = complex_column(
        test,
        "p_real",
        "p_imag",
    )

    pr = complex_column(
        ref,
        "p_real",
        "p_imag",
    )

    dpt = complex_column(
        test,
        "pprime_real",
        "pprime_imag",
    )

    dpr = complex_column(
        ref,
        "pprime_real",
        "pprime_imag",
    )

    lo = max(
        float(
            yt.min()
        ),
        float(
            yr.min()
        ),
    )

    hi = min(
        float(
            yt.max()
        ),
        float(
            yr.max()
        ),
    )

    if core_limit is not None:

        lo = max(
            lo,
            -float(
                core_limit
            ),
        )

        hi = min(
            hi,
            float(
                core_limit
            ),
        )

    mask = (
        (yt >= lo - 1e-12)
        &
        (yt <= hi + 1e-12)
    )

    y = yt[
        mask
    ]

    p = pt[
        mask
    ]

    dp = dpt[
        mask
    ]

    p_ref = interp_complex(
        y,
        yr,
        pr,
    )

    dp_ref = interp_complex(
        y,
        yr,
        dpr,
    )

    np_test = norm_l2(
        p,
        y,
    )

    np_ref = norm_l2(
        p_ref,
        y,
    )

    ndp_ref = norm_l2(
        dp_ref,
        y,
    )

    if (
        np_test <= 0
        or np_ref <= 0
        or ndp_ref <= 0
    ):

        raise RuntimeError(
            "Invalid modal norm."
        )

    inner = np.trapz(
        np.conj(p)
        * p_ref,
        y,
    )

    overlap = float(
        abs(inner)
        /
        (
            np_test
            * np_ref
        )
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

    # IMPORTANT:
    # same phase is applied to p and p'.
    # p' is not independently phase-aligned.
    p_aligned = (
        phase * p
    )

    dp_aligned = (
        phase * dp
    )

    p_rel = float(
        norm_l2(
            p_aligned
            - p_ref,
            y,
        )
        / np_ref
    )

    dp_rel = float(
        norm_l2(
            dp_aligned
            - dp_ref,
            y,
        )
        / ndp_ref
    )

    return {
        "n_compare":
            int(
                len(y)
            ),

        "y_min":
            float(
                y.min()
            ),

        "y_max":
            float(
                y.max()
            ),

        "pressure_overlap":
            overlap,

        "one_minus_pressure_overlap":
            float(
                max(
                    0.0,
                    1.0 - overlap,
                )
            ),

        "pressure_rel_l2":
            p_rel,

        "pressure_prime_rel_l2":
            dp_rel,
    }


def reconstruct(
    *,
    branch,
    Mach,
    alpha,
    c,
    output_dy,
):

    settings = SolverSettings(
        name=(
            f"C10d_dy{output_dy:g}"
        ),
        extent=EXTENT,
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
        output_dy=output_dy,
        method=METHOD,
        base_flow=JET,
    )

    right = integrate_branch(
        side="right",
        Mach=Mach,
        alpha=alpha,
        c=c,
        settings=settings,
        output_dy=output_dy,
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

    expected = (
        EXPECTED_PARITY[
            branch
        ]
    )

    error_key = (
        "odd_center_error"
        if expected == "odd"
        else
        "even_center_error"
    )

    canonical = (
        symmetrize_mode_from_positive_half(
            raw,
            parity=expected,
        )
    )

    record = {
        "output_dy":
            float(
                output_dy
            ),

        "n_mode_points":
            int(
                len(
                    canonical
                )
            ),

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

        "gamma_mismatch_at_match":
            float(
                matching[
                    "complex_gamma_mismatch_at_match"
                ]
            ),
    }

    return (
        record,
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
        point[
            "branch"
        ]
    )

    Mach = float(
        point[
            "Mach"
        ]
    )

    alpha = float(
        point[
            "alpha"
        ]
    )

    C9_cr = float(
        point[
            "C9_cr"
        ]
    )

    C9_ci = float(
        point[
            "C9_ci"
        ]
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
                point[
                    "reason"
                ]
            ),

        "extent":
            EXTENT,

        "max_step":
            MAX_STEP,

        "rtol":
            RTOL,

        "atol":
            ATOL,
    }

    records = {}
    modes = {}

    print(
        "=" * 100
    )

    print(
        f"C10d | task={args.task} | "
        f"branch={branch} | "
        f"M={Mach:.9g} | "
        f"alpha={alpha:.9g}"
    )

    print(
        "=" * 100
    )

    for dy in OUTPUT_DYS:

        print()
        print(
            f"[output_dy={dy:g}]"
        )

        try:

            rec, mode = reconstruct(
                branch=branch,
                Mach=Mach,
                alpha=alpha,
                c=c,
                output_dy=dy,
            )

            records[dy] = {
                **base,
                **rec,
                "success":
                    True,
            }

            modes[dy] = mode

            print(
                "n =",
                rec[
                    "n_mode_points"
                ],
                "| residual =",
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

            records[dy] = {
                **base,

                "output_dy":
                    dy,

                "success":
                    False,

                "failure_reason":
                    (
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
            }

            modes[dy] = None

    ref = modes[
        REFERENCE_DY
    ]

    if ref is not None:

        for dy in OUTPUT_DYS:

            if modes[
                dy
            ] is None:

                continue

            full = mode_metrics(
                modes[dy],
                ref,
                core_limit=None,
            )

            core = mode_metrics(
                modes[dy],
                ref,
                core_limit=10.0,
            )

            for (
                key,
                value,
            ) in full.items():

                records[
                    dy
                ][
                    f"full_{key}"
                ] = value

            for (
                key,
                value,
            ) in core.items():

                records[
                    dy
                ][
                    f"core_{key}"
                ] = value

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
            records[dy]
            for dy in OUTPUT_DYS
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
