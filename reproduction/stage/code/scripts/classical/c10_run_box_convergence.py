#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from base_flows.profiles import BickleyJet

from classical_solver.riccati_shooting import (
    SolverSettings,
    solve_once,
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
    / "box"
    / "shards"
)

BOXES = [
    15.0,
    20.0,
    30.0,
    40.0,
    60.0,
]

REFERENCE_BOX = max(BOXES)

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

ROOT_CONFIG = {
    "root_tolerance":
        1.0e-9,

    "cr_half_width":
        0.01,

    "ci_factor":
        100.0,

    "max_nfev":
        300,
}


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--task",
        type=int,
        required=True,
    )

    return p.parse_args()


def pressure_complex(
    frame: pd.DataFrame,
) -> np.ndarray:

    return (
        frame["p_real"].to_numpy(
            dtype=float
        )
        + 1j
        * frame["p_imag"].to_numpy(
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
        + 1j
        * np.interp(
            x_new,
            x,
            z.imag,
        )
    )


def modal_metrics(
    test: pd.DataFrame,
    ref: pd.DataFrame,
    *,
    core_limit: float | None = None,
):

    yt = test["y"].to_numpy(
        dtype=float
    )

    pt = pressure_complex(
        test
    )

    yr = ref["y"].to_numpy(
        dtype=float
    )

    pr = pressure_complex(
        ref
    )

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
            +float(core_limit),
        )

    mask = (
        (yt >= lo - 1.0e-12)
        & (yt <= hi + 1.0e-12)
    )

    y = yt[mask]
    p = pt[mask]

    if len(y) < 3:
        raise RuntimeError(
            "Insufficient modal comparison points."
        )

    q = interp_complex(
        y,
        yr,
        pr,
    )

    nt = float(
        np.sqrt(
            np.trapz(
                np.abs(p) ** 2,
                y,
            )
        )
    )

    nr = float(
        np.sqrt(
            np.trapz(
                np.abs(q) ** 2,
                y,
            )
        )
    )

    if (
        nt <= 0.0
        or nr <= 0.0
        or not np.isfinite(nt)
        or not np.isfinite(nr)
    ):
        raise RuntimeError(
            "Invalid modal norm."
        )

    inner = np.trapz(
        np.conj(p) * q,
        y,
    )

    overlap = float(
        abs(inner)
        / (nt * nr)
    )

    if abs(inner) > 0.0:

        phase = (
            inner
            / abs(inner)
        )

    else:

        phase = 1.0 + 0.0j

    aligned = (
        phase * p
    )

    rel_l2 = float(
        np.sqrt(
            np.trapz(
                np.abs(
                    aligned - q
                ) ** 2,
                y,
            )
        )
        / nr
    )

    return {
        "n_compare":
            int(len(y)),

        "compare_y_min":
            float(y.min()),

        "compare_y_max":
            float(y.max()),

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
    }


def run_one_box(
    *,
    branch,
    Mach,
    alpha,
    seed_cr,
    seed_ci,
    extent,
):

    settings = SolverSettings(
        name=(
            f"C10a_L{extent:g}"
        ),
        extent=float(extent),
        matching_y=MATCHING_Y,
        max_step=MAX_STEP,
        rtol=RTOL,
        atol=ATOL,
    )

    root = solve_once(
        Mach=float(Mach),
        alpha=float(alpha),
        seed_cr=float(seed_cr),
        seed_ci=float(seed_ci),
        settings=settings,
        config=dict(ROOT_CONFIG),
        base_flow=JET,
        parameterization=None,
    )

    accepted = bool(
        root.get(
            "accepted",
            False,
        )
    )

    record = {
        "extent":
            float(extent),

        "root_accepted":
            accepted,

        "solver_name":
            root.get(
                "solver_name",
                root.get(
                    "setting",
                    "",
                ),
            ),

        "parameterization":
            root.get(
                "parameterization",
                "",
            ),

        "root_residual_norm":
            float(
                root.get(
                    "residual_norm",
                    np.nan,
                )
            ),

        "nfev":
            float(
                root.get(
                    "nfev",
                    np.nan,
                )
            ),
    }

    if not accepted:

        record[
            "failure_reason"
        ] = root.get(
            "failure_reason",
            root.get(
                "message",
                "root_not_accepted",
            )
        )

        return (
            record,
            None,
        )

    cr = float(
        root["cr"]
    )

    ci = float(
        root["ci"]
    )

    c = complex(
        cr,
        ci,
    )

    record.update(
        {
            "cr":
                cr,

            "ci":
                ci,
        }
    )

    left = integrate_branch(
        side="left",
        Mach=float(Mach),
        alpha=float(alpha),
        c=c,
        settings=settings,
        output_dy=OUTPUT_DY,
        method=METHOD,
        base_flow=JET,
    )

    right = integrate_branch(
        side="right",
        Mach=float(Mach),
        alpha=float(alpha),
        c=c,
        settings=settings,
        output_dy=OUTPUT_DY,
        method=METHOD,
        base_flow=JET,
    )

    raw_mode, matching = (
        reconstruct_mode(
            left,
            right,
        )
    )

    parity = (
        classify_pressure_parity_from_center(
            raw_mode
        )
    )

    expected = (
        EXPECTED_PARITY[
            branch
        ]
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

    expected_error = float(
        parity.get(
            expected_error_key,
            np.nan,
        )
    )

    parity_pass = bool(
        preferred == expected
    )

    canonical_mode = (
        symmetrize_mode_from_positive_half(
            raw_mode,
            parity=expected,
        )
    )

    p = pressure_complex(
        canonical_mode
    )

    boundary_amp = float(
        max(
            abs(p[0]),
            abs(p[-1]),
        )
        / max(
            np.max(
                np.abs(p)
            ),
            1.0e-300,
        )
    )

    record.update(
        {
            "expected_parity":
                expected,

            "preferred_parity_raw":
                preferred,

            "raw_parity_pass":
                parity_pass,

            "raw_expected_parity_error":
                expected_error,

            "raw_parity_separation_ratio":
                float(
                    parity.get(
                        "separation_ratio",
                        np.nan,
                    )
                ),

            "gamma_mismatch_at_match":
                float(
                    matching.get(
                        "complex_gamma_mismatch_at_match",
                        np.nan,
                    )
                ),

            "delta_kappa_at_match":
                float(
                    matching.get(
                        "delta_kappa_at_match",
                        np.nan,
                    )
                ),

            "delta_q_at_match":
                float(
                    matching.get(
                        "delta_q_at_match",
                        np.nan,
                    )
                ),

            "boundary_amplitude_diagnostic":
                boundary_amp,

            "n_mode_points":
                int(
                    len(
                        canonical_mode
                    )
                ),
        }
    )

    return (
        record,
        canonical_mode,
    )


def main():

    args = parse_args()

    df = pd.read_csv(
        CALIB
    )

    if (
        args.task < 0
        or args.task >= len(df)
    ):

        raise RuntimeError(
            f"Task {args.task} outside "
            f"[0,{len(df)-1}]"
        )

    point = df.iloc[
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

        "max_step":
            MAX_STEP,

        "rtol":
            RTOL,

        "atol":
            ATOL,

        "output_dy":
            OUTPUT_DY,

        "matching_y":
            MATCHING_Y,

        "method":
            METHOD,
    }

    records = {}
    modes = {}

    print(
        "=" * 100
    )

    print(
        f"C10a | task={args.task} | "
        f"branch={branch} | "
        f"M={Mach:.6f} | "
        f"alpha={alpha:.6f}"
    )

    print(
        "=" * 100
    )

    for extent in BOXES:

        print()
        print(
            f"[L={extent:g}]"
        )

        try:

            rec, mode = (
                run_one_box(
                    branch=branch,
                    Mach=Mach,
                    alpha=alpha,
                    seed_cr=C9_cr,
                    seed_ci=C9_ci,
                    extent=extent,
                )
            )

            rec = {
                **base,
                **rec,
            }

            if rec[
                "root_accepted"
            ]:

                rec[
                    "spectral_delta_C9"
                ] = float(
                    np.hypot(
                        rec["cr"]
                        - C9_cr,
                        rec["ci"]
                        - C9_ci,
                    )
                )

                print(
                    "root:",
                    rec["cr"],
                    rec["ci"],
                    "| delta C9 =",
                    rec[
                        "spectral_delta_C9"
                    ],
                )

                print(
                    "raw parity:",
                    rec[
                        "preferred_parity_raw"
                    ],
                    "| pass =",
                    rec[
                        "raw_parity_pass"
                    ],
                )

                print(
                    "gamma mismatch =",
                    rec[
                        "gamma_mismatch_at_match"
                    ],
                )

            else:

                print(
                    "ROOT NOT ACCEPTED:",
                    rec.get(
                        "failure_reason",
                        "",
                    ),
                )

            records[
                extent
            ] = rec

            modes[
                extent
            ] = mode

        except Exception as exc:

            print(
                "ERROR:",
                repr(exc),
            )

            traceback.print_exc()

            records[
                extent
            ] = {
                **base,

                "extent":
                    float(extent),

                "root_accepted":
                    False,

                "failure_reason":
                    (
                        "exception: "
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
            }

            modes[
                extent
            ] = None

    ref_rec = records[
        REFERENCE_BOX
    ]

    ref_mode = modes[
        REFERENCE_BOX
    ]

    for extent in BOXES:

        rec = records[
            extent
        ]

        rec[
            "reference_extent"
        ] = REFERENCE_BOX

        if (
            not rec.get(
                "root_accepted",
                False,
            )
            or not ref_rec.get(
                "root_accepted",
                False,
            )
            or modes[extent] is None
            or ref_mode is None
        ):

            continue

        rec[
            "spectral_delta_Lref"
        ] = float(
            np.hypot(
                rec["cr"]
                - ref_rec["cr"],
                rec["ci"]
                - ref_rec["ci"],
            )
        )

        full = modal_metrics(
            modes[extent],
            ref_mode,
            core_limit=None,
        )

        core = modal_metrics(
            modes[extent],
            ref_mode,
            core_limit=10.0,
        )

        for key, value in full.items():

            rec[
                f"full_{key}"
            ] = value

        for key, value in core.items():

            rec[
                f"core_{key}"
            ] = value

    out = pd.DataFrame(
        [
            records[L]
            for L in BOXES
        ]
    )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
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
