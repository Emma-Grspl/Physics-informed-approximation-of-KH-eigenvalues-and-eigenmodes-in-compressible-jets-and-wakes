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
    / "spectral_center_refinement"
    / "shards"
)

JET = BickleyJet()

METHOD = "DOP853"

RTOL = 1e-12
ATOL = 1e-14

ROOT_TARGET = 1e-10

MAX_CORRECTION = 1e-3

CENTER_SETTINGS = [
    SolverSettings(
        name="center_L15_y0_h01",
        extent=15.0,
        matching_y=0.0,
        max_step=0.1,
        rtol=RTOL,
        atol=ATOL,
    ),
    SolverSettings(
        name="center_L40_y0_h01",
        extent=40.0,
        matching_y=0.0,
        max_step=0.1,
        rtol=RTOL,
        atol=ATOL,
    ),
]

CHECK_SETTINGS = {
    "L15_y0":
        CENTER_SETTINGS[0],

    "L40_y0":
        CENTER_SETTINGS[1],

    "L15_y05":
        SolverSettings(
            name="check_L15_y05",
            extent=15.0,
            matching_y=0.5,
            max_step=0.1,
            rtol=RTOL,
            atol=ATOL,
        ),

    "L40_y05":
        SolverSettings(
            name="check_L40_y05",
            extent=40.0,
            matching_y=0.5,
            max_step=0.1,
            rtol=RTOL,
            atol=ATOL,
        ),

    "L15_y1":
        SolverSettings(
            name="check_L15_y1",
            extent=15.0,
            matching_y=1.0,
            max_step=0.1,
            rtol=RTOL,
            atol=ATOL,
        ),
}

MODAL_SETTINGS = SolverSettings(
    name="modal_final",
    extent=15.0,
    matching_y=1.0,
    max_step=0.4,
    rtol=RTOL,
    atol=ATOL,
)

ATTEMPTS = [
    (
        "log_narrow",
        "log_ci",
        {
            "root_tolerance": ROOT_TARGET,
            "cr_half_width": 0.002,
            "ci_factor": 20.0,
            "max_nfev": 1000,
        },
    ),
    (
        "linear_narrow",
        "linear_ci",
        {
            "root_tolerance": ROOT_TARGET,
            "cr_half_width": 0.002,
            "ci_factor": 20.0,
            "max_nfev": 1000,
            "direct_ci_switch": 1.0,
        },
    ),
    (
        "log_wide",
        "log_ci",
        {
            "root_tolerance": ROOT_TARGET,
            "cr_half_width": 0.01,
            "ci_factor": 100.0,
            "max_nfev": 1500,
        },
    ),
    (
        "linear_wide",
        "linear_ci",
        {
            "root_tolerance": ROOT_TARGET,
            "cr_half_width": 0.01,
            "ci_factor": 100.0,
            "max_nfev": 1500,
            "direct_ci_switch": 1.0,
        },
    ),
]


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--task",
        required=True,
        type=int,
    )

    return p.parse_args()


def direct_residual(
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


def modal_parity(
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

    return {
        "preferred_parity":
            str(
                diag.get(
                    "preferred_parity",
                    "",
                )
            ),

        "even_error":
            float(
                diag.get(
                    "even_center_error",
                    np.nan,
                )
            ),

        "odd_error":
            float(
                diag.get(
                    "odd_center_error",
                    np.nan,
                )
            ),
    }


def evaluate_candidate(
    *,
    Mach,
    alpha,
    cr,
    ci,
    seed_cr,
    seed_ci,
):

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

    residuals = {}

    for name, settings in (
        CHECK_SETTINGS.items()
    ):

        residuals[name] = (
            direct_residual(
                Mach=Mach,
                alpha=alpha,
                c=c,
                settings=settings,
            )
        )

    parity = modal_parity(
        Mach=Mach,
        alpha=alpha,
        c=c,
    )

    center_strict = bool(
        residuals["L15_y0"]
        <= ROOT_TARGET
        and
        residuals["L40_y0"]
        <= ROOT_TARGET
    )

    admissible = bool(
        ci > 0.0
        and correction
        <= MAX_CORRECTION
        and parity[
            "preferred_parity"
        ]
        == "even"
    )

    return {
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

        "residual_L15_y0":
            residuals[
                "L15_y0"
            ],

        "residual_L40_y0":
            residuals[
                "L40_y0"
            ],

        "residual_L15_y05":
            residuals[
                "L15_y05"
            ],

        "residual_L40_y05":
            residuals[
                "L40_y05"
            ],

        "residual_L15_y1":
            residuals[
                "L15_y1"
            ],

        "preferred_parity":
            parity[
                "preferred_parity"
            ],

        "even_center_error":
            parity[
                "even_error"
            ],

        "odd_center_error":
            parity[
                "odd_error"
            ],

        "center_strict":
            center_strict,

        "admissible":
            admissible,

        "center_certified":
            bool(
                center_strict
                and admissible
            ),
    }


def main():

    args = parse_args()

    points = pd.read_csv(
        INPUT
    )

    if not (
        0 <= args.task < len(points)
    ):

        raise RuntimeError(
            "Invalid C10i task."
        )

    point = points.iloc[
        args.task
    ]

    branch = str(
        point["branch"]
    )

    if branch != "B":

        raise RuntimeError(
            "C10i center formulation is "
            "only valid here for branch B."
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
        f"C10i task={args.task} "
        f"global_index="
        f"{int(point['global_index'])} "
        f"M={Mach:.6f} "
        f"alpha={alpha:.6f}"
    )

    print(
        f"seed c="
        f"{seed_cr:.12e}"
        f"+{seed_ci:.12e}i"
    )

    print("=" * 110)

    # First evaluate the seed itself.
    seed_eval = evaluate_candidate(
        Mach=Mach,
        alpha=alpha,
        cr=seed_cr,
        ci=seed_ci,
        seed_cr=seed_cr,
        seed_ci=seed_ci,
    )

    print()
    print("SEED DIAGNOSTICS")

    for k, v in (
        seed_eval.items()
    ):

        print(
            f"  {k}: {v}"
        )

    candidates = []
    trace = []

    # Solve independently at L=15 and L=40.
    for settings in CENTER_SETTINGS:

        for (
            attempt_name,
            parameterization,
            config,
        ) in ATTEMPTS:

            name = (
                f"{settings.name}_"
                f"{attempt_name}"
            )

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
                    config=dict(
                        config
                    ),
                    base_flow=JET,
                    parameterization=(
                        parameterization
                    ),
                )

                cr = float(
                    result["cr"]
                )

                ci = float(
                    result["ci"]
                )

                candidate = (
                    evaluate_candidate(
                        Mach=Mach,
                        alpha=alpha,
                        cr=cr,
                        ci=ci,
                        seed_cr=seed_cr,
                        seed_ci=seed_ci,
                    )
                )

                candidate[
                    "attempt"
                ] = name

                candidate[
                    "solver_accepted"
                ] = bool(
                    result.get(
                        "accepted",
                        False,
                    )
                )

                candidate[
                    "optimizer_nfev"
                ] = int(
                    result.get(
                        "optimizer_nfev",
                        -1,
                    )
                )

                candidates.append(
                    candidate
                )

                trace.append(
                    candidate.copy()
                )

                print(
                    "  c =",
                    f"{cr:.12e}",
                    f"{ci:.12e}",
                )

                print(
                    "  nfev =",
                    candidate[
                        "optimizer_nfev"
                    ],
                )

                print(
                    "  center residuals =",
                    candidate[
                        "residual_L15_y0"
                    ],
                    candidate[
                        "residual_L40_y0"
                    ],
                )

                print(
                    "  y=.5 residuals =",
                    candidate[
                        "residual_L15_y05"
                    ],
                    candidate[
                        "residual_L40_y05"
                    ],
                )

                print(
                    "  parity =",
                    candidate[
                        "preferred_parity"
                    ],
                )

                print(
                    "  center certified =",
                    candidate[
                        "center_certified"
                    ],
                )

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

    good = [
        x
        for x in candidates
        if x[
            "center_certified"
        ]
    ]

    if good:

        good.sort(
            key=lambda x: (
                max(
                    x[
                        "residual_L15_y0"
                    ],
                    x[
                        "residual_L40_y0"
                    ],
                ),
                x[
                    "correction_norm"
                ],
            )
        )

        best = good[0]

    elif candidates:

        candidates.sort(
            key=lambda x: (
                max(
                    x[
                        "residual_L15_y0"
                    ],
                    x[
                        "residual_L40_y0"
                    ],
                ),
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
            "residual_L15_y0": np.nan,
            "residual_L40_y0": np.nan,
            "residual_L15_y05": np.nan,
            "residual_L40_y05": np.nan,
            "residual_L15_y1": np.nan,
            "preferred_parity": "",
            "even_center_error": np.nan,
            "odd_center_error": np.nan,
            "center_strict": False,
            "admissible": False,
            "center_certified": False,
            "solver_accepted": False,
            "optimizer_nfev": -1,
        }

    out = point.to_dict()

    out[
        "seed_cr"
    ] = seed_cr

    out[
        "seed_ci"
    ] = seed_ci

    for key, value in (
        seed_eval.items()
    ):

        out[
            f"seed_{key}"
        ] = value

    out.update(
        best
    )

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
    print("=" * 110)
    print("FINAL")
    print("=" * 110)

    for k, v in (
        best.items()
    ):

        print(
            f"{k}: {v}"
        )

    print()
    print(
        "Wrote:",
        outfile,
    )


if __name__ == "__main__":
    main()
