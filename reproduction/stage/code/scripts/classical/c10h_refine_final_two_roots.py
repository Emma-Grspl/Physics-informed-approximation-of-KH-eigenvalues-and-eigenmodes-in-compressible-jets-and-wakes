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
    matching_residual,
    solve_once,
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
    / "assets"
    / "manifests"
    / "classical_global_v1"
    / "C10H_FINAL_TWO_POINTS.csv"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "spectral_final_refinement"
    / "shards"
)


JET = BickleyJet()

METHOD = "DOP853"

RTOL = 1e-12
ATOL = 1e-14

TARGET = 1e-10
CERT = 1e-8

MAX_CORRECTION = 1e-3


CERT_SETTINGS = [
    SolverSettings(
        name="cert_L15_y05_h01",
        extent=15.0,
        matching_y=0.5,
        max_step=0.1,
        rtol=RTOL,
        atol=ATOL,
    ),

    SolverSettings(
        name="cert_L40_y05_h01",
        extent=40.0,
        matching_y=0.5,
        max_step=0.1,
        rtol=RTOL,
        atol=ATOL,
    ),
]


SOLVE_ATTEMPTS = [
    (
        "L15_log_narrow",
        CERT_SETTINGS[0],
        "log_ci",
        {
            "root_tolerance": TARGET,
            "cr_half_width": 0.002,
            "ci_factor": 20.0,
            "max_nfev": 600,
        },
    ),

    (
        "L15_linear_narrow",
        CERT_SETTINGS[0],
        "linear_ci",
        {
            "root_tolerance": TARGET,
            "cr_half_width": 0.002,
            "ci_factor": 20.0,
            "max_nfev": 600,
            "direct_ci_switch": 1.0,
        },
    ),

    (
        "L40_log_narrow",
        CERT_SETTINGS[1],
        "log_ci",
        {
            "root_tolerance": TARGET,
            "cr_half_width": 0.002,
            "ci_factor": 20.0,
            "max_nfev": 800,
        },
    ),

    (
        "L40_linear_narrow",
        CERT_SETTINGS[1],
        "linear_ci",
        {
            "root_tolerance": TARGET,
            "cr_half_width": 0.002,
            "ci_factor": 20.0,
            "max_nfev": 800,
            "direct_ci_switch": 1.0,
        },
    ),

    (
        "L40_log_wide",
        CERT_SETTINGS[1],
        "log_ci",
        {
            "root_tolerance": TARGET,
            "cr_half_width": 0.01,
            "ci_factor": 100.0,
            "max_nfev": 1200,
        },
    ),

    (
        "L40_linear_wide",
        CERT_SETTINGS[1],
        "linear_ci",
        {
            "root_tolerance": TARGET,
            "cr_half_width": 0.01,
            "ci_factor": 100.0,
            "max_nfev": 1200,
            "direct_ci_switch": 1.0,
        },
    ),
]


MODAL_SETTINGS = SolverSettings(
    name="C10_modal_final",
    extent=15.0,
    matching_y=1.0,
    max_step=0.4,
    rtol=RTOL,
    atol=ATOL,
)


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--task",
        required=True,
        type=int,
    )

    return p.parse_args()


def residual_at(
    *,
    Mach,
    alpha,
    c,
    settings,
):

    r = matching_residual(
        Mach=Mach,
        alpha=alpha,
        c=c,
        base_flow=JET,
        settings=settings,
        method=METHOD,
    )

    return float(
        r["residual_norm"]
    )


def parity_at_modal_settings(
    *,
    Mach,
    alpha,
    c,
):

    left = integrate_branch(
        side="left",
        Mach=Mach,
        alpha=alpha,
        c=c,
        settings=MODAL_SETTINGS,
        output_dy=0.04,
        method=METHOD,
        base_flow=JET,
    )

    right = integrate_branch(
        side="right",
        Mach=Mach,
        alpha=alpha,
        c=c,
        settings=MODAL_SETTINGS,
        output_dy=0.04,
        method=METHOD,
        base_flow=JET,
    )

    raw, _ = reconstruct_mode(
        left,
        right,
    )

    diag = (
        classify_pressure_parity_from_center(
            raw
        )
    )

    return str(
        diag.get(
            "preferred_parity",
            "",
        )
    )


def main():

    args = parse_args()

    df = pd.read_csv(
        INPUT
    )

    if not (
        0 <= args.task < len(df)
    ):

        raise RuntimeError(
            "Invalid C10h task."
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

    seed_cr = float(
        point["cr_candidate"]
    )

    seed_ci = float(
        point["ci_candidate"]
    )

    print("=" * 110)

    print(
        f"C10h task={args.task} "
        f"global_index="
        f"{int(point['global_index'])} "
        f"branch={branch} "
        f"M={Mach:.6f} "
        f"alpha={alpha:.6f}"
    )

    print("=" * 110)

    candidates = []
    trace = []

    for (
        name,
        settings,
        parameterization,
        config,
    ) in SOLVE_ATTEMPTS:

        print()
        print(
            f"[{name}]"
        )

        try:

            result = solve_once(
                Mach=Mach,
                alpha=alpha,
                seed_cr=seed_cr,
                seed_ci=seed_ci,
                settings=settings,
                config=dict(config),
                base_flow=JET,
                parameterization=parameterization,
            )

            cr = float(
                result["cr"]
            )

            ci = float(
                result["ci"]
            )

            if not (
                np.isfinite(cr)
                and np.isfinite(ci)
            ):

                raise RuntimeError(
                    "Non-finite root returned."
                )

            c = complex(
                cr,
                ci,
            )

            correction = float(
                np.hypot(
                    cr - seed_cr,
                    ci - seed_ci,
                )
            )

            residual_L15 = residual_at(
                Mach=Mach,
                alpha=alpha,
                c=c,
                settings=CERT_SETTINGS[0],
            )

            residual_L40 = residual_at(
                Mach=Mach,
                alpha=alpha,
                c=c,
                settings=CERT_SETTINGS[1],
            )

            max_residual = max(
                residual_L15,
                residual_L40,
            )

            parity = ""

            if (
                ci > 0.0
                and correction
                <= MAX_CORRECTION
                and max_residual
                <= CERT
            ):

                parity = (
                    parity_at_modal_settings(
                        Mach=Mach,
                        alpha=alpha,
                        c=c,
                    )
                )

            certified = bool(
                ci > 0.0
                and correction
                <= MAX_CORRECTION
                and residual_L15
                <= CERT
                and residual_L40
                <= CERT
                and parity == "even"
            )

            strict = bool(
                certified
                and residual_L15
                <= TARGET
                and residual_L40
                <= TARGET
            )

            candidate = {
                "attempt":
                    name,

                "cr_refined":
                    cr,

                "ci_refined":
                    ci,

                "delta_cr":
                    cr - seed_cr,

                "delta_ci":
                    ci - seed_ci,

                "correction_norm":
                    correction,

                "residual_L15_y05":
                    residual_L15,

                "residual_L40_y05":
                    residual_L40,

                "max_cert_residual":
                    max_residual,

                "preferred_parity":
                    parity,

                "certified":
                    certified,

                "strict":
                    strict,

                "solver_accepted":
                    bool(
                        result.get(
                            "accepted",
                            False,
                        )
                    ),

                "optimizer_nfev":
                    int(
                        result.get(
                            "optimizer_nfev",
                            -1,
                        )
                    ),
            }

            candidates.append(
                candidate
            )

            trace.append(
                candidate.copy()
            )

            print(
                f"c=({cr:.12e},"
                f"{ci:.12e})"
            )

            print(
                "correction =",
                f"{correction:.6e}"
            )

            print(
                "L15 residual =",
                f"{residual_L15:.6e}"
            )

            print(
                "L40 residual =",
                f"{residual_L40:.6e}"
            )

            print(
                "parity =",
                parity,
            )

            print(
                "certified =",
                certified,
                "| strict =",
                strict,
            )

            if strict:
                break

        except Exception as exc:

            traceback.print_exc()

            trace.append(
                {
                    "attempt":
                        name,

                    "exception":
                        (
                            f"{type(exc).__name__}: "
                            f"{exc}"
                        ),
                }
            )

    certified_candidates = [
        c
        for c in candidates
        if c[
            "certified"
        ]
    ]

    if certified_candidates:

        certified_candidates.sort(
            key=lambda x: (
                not x[
                    "strict"
                ],
                x[
                    "max_cert_residual"
                ],
                x[
                    "correction_norm"
                ],
            )
        )

        best = (
            certified_candidates[0]
        )

    elif candidates:

        candidates.sort(
            key=lambda x: (
                x[
                    "max_cert_residual"
                ],
                x[
                    "correction_norm"
                ],
            )
        )

        best = candidates[0]

    else:

        best = {
            "attempt": "",
            "cr_refined": np.nan,
            "ci_refined": np.nan,
            "delta_cr": np.nan,
            "delta_ci": np.nan,
            "correction_norm": np.nan,
            "residual_L15_y05": np.nan,
            "residual_L40_y05": np.nan,
            "max_cert_residual": np.nan,
            "preferred_parity": "",
            "certified": False,
            "strict": False,
            "solver_accepted": False,
            "optimizer_nfev": -1,
        }

    out = point.to_dict()

    out.update(
        best
    )

    out[
        "seed_cr"
    ] = seed_cr

    out[
        "seed_ci"
    ] = seed_ci

    out[
        "attempt_trace"
    ] = json.dumps(
        trace,
        separators=(
            ",",
            ":",
        ),
    )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outfile = (
        OUTDIR
        / f"task_{args.task:02d}.csv"
    )

    pd.DataFrame(
        [out]
    ).to_csv(
        outfile,
        index=False,
    )

    print()
    print(
        "FINAL"
    )

    print(
        json.dumps(
            {
                k: (
                    bool(v)
                    if isinstance(
                        v,
                        np.bool_,
                    )
                    else v
                )
                for k, v in best.items()
            },
            indent=2,
            default=float,
        )
    )

    print()
    print(
        "Wrote:",
        outfile,
    )


if __name__ == "__main__":
    main()
