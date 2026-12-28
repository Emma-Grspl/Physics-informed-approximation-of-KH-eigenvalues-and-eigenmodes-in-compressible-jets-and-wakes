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
    / "C10F_REFINEMENT_POINTS.csv"
)

OUTDIR = (
    ROOT
    / "results"
    / "classical"
    / "global_v1"
    / "spectral_refinement"
    / "shards"
)

EXTENT = 15.0
MATCHING_Y = 1.0
MAX_STEP = 0.4

RTOL = 1.0e-12
ATOL = 1.0e-14

OUTPUT_DY = 0.04
METHOD = "DOP853"

# Optimization target.
STRICT_TARGET = 1.0e-10

# Final C10 spectral certification threshold.
FINAL_CERTIFICATION = 1.0e-8

# Branch-preservation guard relative to the already validated C9 root.
MAX_CORRECTION = 1.0e-3

JET = BickleyJet()

EXPECTED_PARITY = {
    "A": "odd",
    "B": "even",
}

SETTINGS = SolverSettings(
    name="C10f_final",
    extent=EXTENT,
    matching_y=MATCHING_Y,
    max_step=MAX_STEP,
    rtol=RTOL,
    atol=ATOL,
)

ATTEMPTS = [
    {
        "name": "log_narrow",
        "parameterization": "log_ci",
        "config": {
            "root_tolerance": STRICT_TARGET,
            "cr_half_width": 0.002,
            "ci_factor": 20.0,
            "max_nfev": 300,
        },
    },
    {
        "name": "log_wide",
        "parameterization": "log_ci",
        "config": {
            "root_tolerance": STRICT_TARGET,
            "cr_half_width": 0.01,
            "ci_factor": 100.0,
            "max_nfev": 600,
        },
    },
    {
        "name": "linear_wide",
        "parameterization": "linear_ci",
        "config": {
            "root_tolerance": STRICT_TARGET,
            "cr_half_width": 0.01,
            "ci_factor": 100.0,
            "max_nfev": 600,
            "direct_ci_switch": 1.0,
        },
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
        default=10,
        type=int,
    )

    return p.parse_args()


def direct_residual(
    *,
    Mach,
    alpha,
    c,
):

    return matching_residual(
        Mach=Mach,
        alpha=alpha,
        c=c,
        base_flow=JET,
        settings=SETTINGS,
        method=METHOD,
    )


def classify_parity(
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
        settings=SETTINGS,
        output_dy=OUTPUT_DY,
        method=METHOD,
        base_flow=JET,
    )

    right = integrate_branch(
        side="right",
        Mach=Mach,
        alpha=alpha,
        c=c,
        settings=SETTINGS,
        output_dy=OUTPUT_DY,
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


def candidate_from_result(
    *,
    result,
    attempt_name,
    Mach,
    alpha,
    seed_cr,
    seed_ci,
    branch,
):

    try:

        cr = float(
            result["cr"]
        )

        ci = float(
            result["ci"]
        )

    except Exception:

        return None

    if not (
        np.isfinite(cr)
        and np.isfinite(ci)
    ):

        return None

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

    try:

        direct = direct_residual(
            Mach=Mach,
            alpha=alpha,
            c=c,
        )

        residual = float(
            direct[
                "residual_norm"
            ]
        )

    except Exception:

        return None

    parity = ""

    # Only spend modal reconstruction time on numerically
    # plausible candidates.
    if (
        ci > 0.0
        and correction <= MAX_CORRECTION
        and residual <= FINAL_CERTIFICATION
    ):

        try:

            parity = classify_parity(
                Mach=Mach,
                alpha=alpha,
                c=c,
            )

        except Exception:

            parity = ""

    expected = EXPECTED_PARITY[
        branch
    ]

    final_certified = bool(
        ci > 0.0
        and correction <= MAX_CORRECTION
        and residual <= FINAL_CERTIFICATION
        and parity == expected
    )

    strict_refined = bool(
        final_certified
        and residual <= STRICT_TARGET
    )

    return {
        "attempt":
            attempt_name,

        "cr_refined":
            cr,

        "ci_refined":
            ci,

        "correction_norm":
            correction,

        "delta_cr":
            float(
                cr - seed_cr
            ),

        "delta_ci":
            float(
                ci - seed_ci
            ),

        "residual_refined":
            residual,

        "preferred_parity":
            parity,

        "expected_parity":
            expected,

        "parity_pass":
            bool(
                parity == expected
            ),

        "strict_refined":
            strict_refined,

        "final_certified":
            final_certified,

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


def refine_point(
    point,
):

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
        point["cr"]
    )

    seed_ci = float(
        point["ci"]
    )

    trace = []
    candidates = []

    for spec in ATTEMPTS:

        name = spec[
            "name"
        ]

        print(
            f"    attempt={name}"
        )

        try:

            result = solve_once(
                Mach=Mach,
                alpha=alpha,
                seed_cr=seed_cr,
                seed_ci=seed_ci,
                settings=SETTINGS,
                config=dict(
                    spec["config"]
                ),
                base_flow=JET,
                parameterization=(
                    spec[
                        "parameterization"
                    ]
                ),
            )

            trace_item = {
                "attempt":
                    name,

                "solver_accepted":
                    bool(
                        result.get(
                            "accepted",
                            False,
                        )
                    ),

                "solver_residual":
                    float(
                        result.get(
                            "residual_norm",
                            np.nan,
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

            candidate = (
                candidate_from_result(
                    result=result,
                    attempt_name=name,
                    Mach=Mach,
                    alpha=alpha,
                    seed_cr=seed_cr,
                    seed_ci=seed_ci,
                    branch=branch,
                )
            )

            if candidate is not None:

                trace_item.update(
                    {
                        "direct_residual":
                            candidate[
                                "residual_refined"
                            ],

                        "correction_norm":
                            candidate[
                                "correction_norm"
                            ],

                        "parity":
                            candidate[
                                "preferred_parity"
                            ],

                        "final_certified":
                            candidate[
                                "final_certified"
                            ],
                    }
                )

                candidates.append(
                    candidate
                )

                print(
                    "      |F|=",
                    f"{candidate['residual_refined']:.3e}",
                    "dc=",
                    f"{candidate['correction_norm']:.3e}",
                    "parity=",
                    candidate[
                        "preferred_parity"
                    ],
                )

                # Narrowest successful strict solve wins immediately.
                if candidate[
                    "strict_refined"
                ]:

                    trace.append(
                        trace_item
                    )

                    break

            trace.append(
                trace_item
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

    valid = [
        c
        for c in candidates
        if c[
            "final_certified"
        ]
    ]

    if valid:

        # Prefer strict solutions; then smallest correction,
        # then smallest residual.
        valid.sort(
            key=lambda x: (
                not x[
                    "strict_refined"
                ],
                x[
                    "correction_norm"
                ],
                x[
                    "residual_refined"
                ],
            )
        )

        best = valid[0]

    elif candidates:

        # Keep best numerical candidate for diagnosis,
        # but it remains uncertified.
        candidates.sort(
            key=lambda x: (
                x[
                    "residual_refined"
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
            "correction_norm": np.nan,
            "delta_cr": np.nan,
            "delta_ci": np.nan,
            "residual_refined": np.nan,
            "preferred_parity": "",
            "expected_parity":
                EXPECTED_PARITY[
                    branch
                ],
            "parity_pass": False,
            "strict_refined": False,
            "final_certified": False,
            "solver_accepted": False,
            "optimizer_nfev": -1,
        }

    return (
        best,
        trace,
    )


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
        start
        + args.chunk_size,
        len(df),
    )

    if start >= len(df):

        raise RuntimeError(
            "Chunk outside candidate table."
        )

    local = df.iloc[
        start:stop
    ]

    rows = []

    print(
        "=" * 110
    )

    print(
        f"C10f chunk={args.chunk_id} "
        f"rows={start}:{stop} "
        f"n={len(local)}"
    )

    print(
        "=" * 110
    )

    for _, point in local.iterrows():

        print()

        print(
            f"refinement_index="
            f"{int(point['refinement_index'])} "
            f"global_index="
            f"{int(point['global_index'])} "
            f"branch={point['branch']} "
            f"M={float(point['Mach']):.6f} "
            f"alpha={float(point['alpha']):.6f} "
            f"old |F|="
            f"{float(point['residual_norm']):.3e}"
        )

        best, trace = (
            refine_point(
                point
            )
        )

        row = point.to_dict()

        # Preserve the C9/audit residual explicitly.
        row[
            "residual_C9"
        ] = float(
            point[
                "residual_norm"
            ]
        )

        row.update(
            best
        )

        row[
            "attempt_trace"
        ] = json.dumps(
            trace,
            separators=(
                ",",
                ":",
            ),
        )

        rows.append(
            row
        )

        print(
            "    FINAL:",
            "certified="
            f"{best['final_certified']}",
            "strict="
            f"{best['strict_refined']}",
            "|F|="
            f"{best['residual_refined']}",
            "dc="
            f"{best['correction_norm']}",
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
