#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SPECTRUM = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_final/"
    / "C10_spectrum_all.csv"
)

J_RANK = (
    ROOT
    / "results/classical/global_v1/"
    / "final_two_audit/"
    / "C10j_candidate_ranking.csv"
)

J2_RANK = (
    ROOT
    / "results/classical/global_v1/"
    / "final_two_audit/"
    / "C10j2_point5000_candidate_ranking.csv"
)

OUTDIR = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_final/analysis"
)

EXPECTED_TOTAL = 8750

EXPECTED_COUNTS = {
    "C9_direct": 7189,
    "C10f_primary": 1431,
    "C10g_alt_matching": 128,
    "C10f_continuity_conditioned": 2,
}

SPECIAL_INDICES = {
    5000,
    8563,
}

# Very conservative guard.
# Actual maximum correction is only ~2.16e-5.
MAX_ALLOWED_DELTA_C = 5.0e-5

# Detect only a genuinely introduced branch discontinuity.
CONTINUITY_ABS_FLOOR = 5.0e-5
CONTINUITY_FACTOR = 5.0

SONIC_ABS_FLOOR = 5.0e-5
SONIC_FACTOR = 5.0


def interpolate_complex(
    x,
    x0,
    z0,
    x1,
    z1,
):

    if not x0 < x < x1:
        raise ValueError(
            "Interpolation point is not bracketed."
        )

    w = (
        (x - x0)
        / (x1 - x0)
    )

    return (
        z0
        + w * (z1 - z0)
    )


def build_axis_audit(
    df,
    axis,
):

    if axis == "alpha":

        group_cols = [
            "branch",
            "Mach",
        ]

        xcol = "alpha"

    elif axis == "Mach":

        group_cols = [
            "branch",
            "alpha",
        ]

        xcol = "Mach"

    else:

        raise ValueError(
            axis
        )

    rows = []

    for key, group in df.groupby(
        group_cols,
        sort=False,
    ):

        g = (
            group.sort_values(
                xcol
            )
            .reset_index(
                drop=True
            )
        )

        if len(g) < 3:
            continue

        for i in range(
            1,
            len(g) - 1,
        ):

            lo = g.iloc[
                i - 1
            ]

            p = g.iloc[
                i
            ]

            hi = g.iloc[
                i + 1
            ]

            xlo = float(
                lo[xcol]
            )

            x = float(
                p[xcol]
            )

            xhi = float(
                hi[xcol]
            )

            if not (
                xlo < x < xhi
            ):
                continue

            zlo_C9 = complex(
                float(
                    lo["cr_C9"]
                ),
                float(
                    lo["ci_C9"]
                ),
            )

            z_C9 = complex(
                float(
                    p["cr_C9"]
                ),
                float(
                    p["ci_C9"]
                ),
            )

            zhi_C9 = complex(
                float(
                    hi["cr_C9"]
                ),
                float(
                    hi["ci_C9"]
                ),
            )

            zlo_final = complex(
                float(
                    lo["cr_final"]
                ),
                float(
                    lo["ci_final"]
                ),
            )

            z_final = complex(
                float(
                    p["cr_final"]
                ),
                float(
                    p["ci_final"]
                ),
            )

            zhi_final = complex(
                float(
                    hi["cr_final"]
                ),
                float(
                    hi["ci_final"]
                ),
            )

            pred_C9 = (
                interpolate_complex(
                    x,
                    xlo,
                    zlo_C9,
                    xhi,
                    zhi_C9,
                )
            )

            pred_final = (
                interpolate_complex(
                    x,
                    xlo,
                    zlo_final,
                    xhi,
                    zhi_final,
                )
            )

            residual_C9 = float(
                abs(
                    z_C9
                    - pred_C9
                )
            )

            residual_final = float(
                abs(
                    z_final
                    - pred_final
                )
            )

            changed = bool(
                p[
                    "C10_validation_class"
                ]
                != "C9_direct"
            )

            threshold = max(
                CONTINUITY_ABS_FLOOR,
                CONTINUITY_FACTOR
                * residual_C9,
            )

            regression_flag = bool(
                changed
                and residual_final
                > threshold
            )

            rows.append(
                {
                    "global_index":
                        int(
                            p[
                                "global_index"
                            ]
                        ),

                    "branch":
                        str(
                            p[
                                "branch"
                            ]
                        ),

                    "Mach":
                        float(
                            p[
                                "Mach"
                            ]
                        ),

                    "alpha":
                        float(
                            p[
                                "alpha"
                            ]
                        ),

                    "axis":
                        axis,

                    "x_lower":
                        xlo,

                    "x":
                        x,

                    "x_upper":
                        xhi,

                    "residual_C9":
                        residual_C9,

                    "residual_final":
                        residual_final,

                    "residual_change":
                        residual_final
                        - residual_C9,

                    "continuity_threshold":
                        threshold,

                    "changed_point":
                        changed,

                    "regression_flag":
                        regression_flag,

                    "validation_class":
                        str(
                            p[
                                "C10_validation_class"
                            ]
                        ),
                }
            )

    return pd.DataFrame(
        rows
    )


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        SPECTRUM
    )

    print(
        "=" * 110
    )

    print(
        "C10l — FINAL GLOBAL SPECTRAL AUDIT"
    )

    print(
        "=" * 110
    )

    failures = []

    # ======================================================
    # Structural checks
    # ======================================================

    print()
    print(
        "STRUCTURAL CHECKS"
    )

    n_total = len(
        df
    )

    n_A = int(
        (
            df[
                "branch"
            ]
            == "A"
        ).sum()
    )

    n_B = int(
        (
            df[
                "branch"
            ]
            == "B"
        ).sum()
    )

    print(
        "rows =",
        n_total,
    )

    print(
        "A =",
        n_A,
    )

    print(
        "B =",
        n_B,
    )

    if n_total != 8750:
        failures.append(
            "Expected 8750 rows."
        )

    if n_A != 3578:
        failures.append(
            "Expected 3578 branch-A rows."
        )

    if n_B != 5172:
        failures.append(
            "Expected 5172 branch-B rows."
        )

    duplicate_coords = int(
        df.duplicated(
            subset=[
                "branch",
                "Mach",
                "alpha",
            ]
        ).sum()
    )

    duplicate_indices = int(
        df[
            "global_index"
        ]
        .duplicated()
        .sum()
    )

    print(
        "duplicate coordinates =",
        duplicate_coords,
    )

    print(
        "duplicate indices =",
        duplicate_indices,
    )

    if duplicate_coords:
        failures.append(
            "Duplicate spectral coordinates."
        )

    if duplicate_indices:
        failures.append(
            "Duplicate global indices."
        )

    finite = bool(
        np.isfinite(
            df[
                [
                    "cr_final",
                    "ci_final",
                ]
            ]
            .to_numpy(
                dtype=float
            )
        ).all()
    )

    positive_ci = bool(
        (
            df[
                "ci_final"
            ]
            > 0.0
        ).all()
    )

    print(
        "all finite =",
        finite,
    )

    print(
        "all ci > 0 =",
        positive_ci,
    )

    if not finite:
        failures.append(
            "Non-finite final eigenvalues."
        )

    if not positive_ci:
        failures.append(
            "Non-positive final ci."
        )

    # ======================================================
    # Validation accounting
    # ======================================================

    print()
    print(
        "=" * 110
    )

    print(
        "VALIDATION ACCOUNTING"
    )

    print(
        "=" * 110
    )

    counts = (
        df[
            "C10_validation_class"
        ]
        .value_counts()
        .to_dict()
    )

    print(
        counts
    )

    if counts != EXPECTED_COUNTS:
        failures.append(
            "Validation-class accounting mismatch."
        )

    threshold_pass = int(
        df[
            "C10_threshold_pass"
        ]
        .astype(str)
        .str.lower()
        .eq("true")
        .sum()
    )

    print(
        "universal threshold pass =",
        threshold_pass,
    )

    if threshold_pass != 8748:
        failures.append(
            "Expected 8748 universal threshold passes."
        )

    # ======================================================
    # Corrections relative to C9
    # ======================================================

    print()
    print(
        "=" * 110
    )

    print(
        "C10 vs C9 CORRECTIONS"
    )

    print(
        "=" * 110
    )

    delta = pd.to_numeric(
        df[
            "delta_c_from_C9"
        ],
        errors="coerce",
    )

    max_delta = float(
        delta.max()
    )

    median_delta = float(
        delta.median()
    )

    p95_delta = float(
        delta.quantile(
            0.95
        )
    )

    p99_delta = float(
        delta.quantile(
            0.99
        )
    )

    print(
        "max    =",
        max_delta,
    )

    print(
        "median =",
        median_delta,
    )

    print(
        "p95    =",
        p95_delta,
    )

    print(
        "p99    =",
        p99_delta,
    )

    if max_delta > MAX_ALLOWED_DELTA_C:
        failures.append(
            "A C10 correction exceeds "
            "the 5e-5 safety guard."
        )

    # ======================================================
    # Local branch continuity
    # ======================================================

    alpha_audit = (
        build_axis_audit(
            df,
            "alpha",
        )
    )

    Mach_audit = (
        build_axis_audit(
            df,
            "Mach",
        )
    )

    continuity = pd.concat(
        [
            alpha_audit,
            Mach_audit,
        ],
        ignore_index=True,
    )

    continuity.to_csv(
        OUTDIR
        / "C10L_CONTINUITY_POINTWISE.csv",
        index=False,
    )

    changed = continuity[
        continuity[
            "changed_point"
        ]
    ]

    regression = changed[
        changed[
            "regression_flag"
        ]
    ]

    print()
    print(
        "=" * 110
    )

    print(
        "LOCAL CONTINUITY"
    )

    print(
        "=" * 110
    )

    print(
        "interior interpolation tests =",
        len(
            continuity
        ),
    )

    print(
        "tests involving changed points =",
        len(
            changed
        ),
    )

    print(
        "introduced continuity regressions =",
        len(
            regression
        ),
    )

    if len(
        changed
    ):

        print(
            "max final local interpolation residual =",
            float(
                changed[
                    "residual_final"
                ].max()
            ),
        )

        print(
            "max increase vs C9 =",
            float(
                changed[
                    "residual_change"
                ].max()
            ),
        )

    if len(
        regression
    ):

        failures.append(
            "C10 introduced local continuity regressions."
        )

        print()
        print(
            "REGRESSION POINTS:"
        )

        print(
            regression[
                [
                    "global_index",
                    "branch",
                    "Mach",
                    "alpha",
                    "axis",
                    "residual_C9",
                    "residual_final",
                    "continuity_threshold",
                    "validation_class",
                ]
            ]
            .to_string(
                index=False
            )
        )

    # ======================================================
    # Sonic neighbourhood
    # ======================================================

    sonic = Mach_audit[
        np.isclose(
            Mach_audit[
                "Mach"
            ],
            1.0,
            atol=1e-12,
            rtol=0.0,
        )
    ].copy()

    sonic[
        "sonic_threshold"
    ] = np.maximum(
        SONIC_ABS_FLOOR,
        SONIC_FACTOR
        * sonic[
            "residual_C9"
        ],
    )

    sonic[
        "sonic_regression"
    ] = (
        sonic[
            "residual_final"
        ]
        > sonic[
            "sonic_threshold"
        ]
    )

    sonic.to_csv(
        OUTDIR
        / "C10L_SONIC_AUDIT.csv",
        index=False,
    )

    sonic_counts = (
        sonic.groupby(
            "branch"
        )
        .size()
        .to_dict()
    )

    sonic_bad = sonic[
        sonic[
            "sonic_regression"
        ]
    ]

    print()
    print(
        "=" * 110
    )

    print(
        "SONIC JOIN / M=1 NEIGHBOURHOOD"
    )

    print(
        "=" * 110
    )

    print(
        "sonic interpolation tests =",
        sonic_counts,
    )

    print(
        "sonic regressions =",
        len(
            sonic_bad
        ),
    )

    sonic_points = df[
        np.isclose(
            df[
                "Mach"
            ],
            1.0,
            atol=1e-12,
            rtol=0.0,
        )
    ]

    sonic_max_delta = float(
        sonic_points[
            "delta_c_from_C9"
        ].max()
    )

    print(
        "max |delta c from C9| at M=1 =",
        sonic_max_delta,
    )

    if not (
        sonic_counts.get(
            "A",
            0,
        )
        > 0
        and
        sonic_counts.get(
            "B",
            0,
        )
        > 0
    ):
        failures.append(
            "Could not audit sonic neighbourhood "
            "for both branches."
        )

    if len(
        sonic_bad
    ):
        failures.append(
            "Sonic-neighbourhood continuity regression."
        )

    if sonic_max_delta > MAX_ALLOWED_DELTA_C:
        failures.append(
            "Excessive C10 correction at M=1."
        )

    # ======================================================
    # Terminal B
    # ======================================================

    terminal_B = df[
        (
            df[
                "branch"
            ]
            == "B"
        )
        &
        (
            df[
                "Mach"
            ]
            >= 1.45
        )
    ].copy()

    terminal_changed = terminal_B[
        terminal_B[
            "C10_validation_class"
        ]
        != "C9_direct"
    ]

    terminal_continuity = continuity[
        (
            continuity[
                "branch"
            ]
            == "B"
        )
        &
        (
            continuity[
                "Mach"
            ]
            >= 1.45
        )
        &
        (
            continuity[
                "changed_point"
            ]
        )
    ]

    terminal_bad = terminal_continuity[
        terminal_continuity[
            "regression_flag"
        ]
    ]

    print()
    print(
        "=" * 110
    )

    print(
        "TERMINAL BRANCH B"
    )

    print(
        "=" * 110
    )

    print(
        "points M>=1.45 =",
        len(
            terminal_B
        ),
    )

    print(
        "changed points =",
        len(
            terminal_changed
        ),
    )

    print(
        "continuity regressions =",
        len(
            terminal_bad
        ),
    )

    print(
        "max correction =",
        float(
            terminal_B[
                "delta_c_from_C9"
            ].max()
        ),
    )

    if len(
        terminal_bad
    ):
        failures.append(
            "Continuity regression in terminal branch B."
        )

    # ======================================================
    # Special conditioned points
    # ======================================================

    print()
    print(
        "=" * 110
    )

    print(
        "SPECIAL CONDITIONED POINTS"
    )

    print(
        "=" * 110
    )

    special = df[
        df[
            "global_index"
        ].isin(
            SPECIAL_INDICES
        )
    ].copy()

    if set(
        special[
            "global_index"
        ].astype(
            int
        )
    ) != SPECIAL_INDICES:

        failures.append(
            "Special indices 5000/8563 not found."
        )

    if not (
        special[
            "C10_validation_class"
        ]
        == "C10f_continuity_conditioned"
    ).all():

        failures.append(
            "Special points have wrong validation class."
        )

    if (
        special[
            "C10_threshold_pass"
        ]
        .astype(str)
        .str.lower()
        .eq("true")
        .any()
    ):

        failures.append(
            "Conditioned points must not be marked "
            "as universal threshold passes."
        )

    # Ensure final root == C10f root.
    special_root_delta = np.hypot(
        special[
            "cr_final"
        ]
        - special[
            "cr_C10f"
        ],
        special[
            "ci_final"
        ]
        - special[
            "ci_C10f"
        ],
    )

    if float(
        special_root_delta.max()
    ) > 1e-14:

        failures.append(
            "Special final roots differ from C10f."
        )

    # 5000: C10f must be first in the dedicated
    # one-sided continuation ranking.
    j2 = pd.read_csv(
        J2_RANK
    )

    row5000 = j2[
        j2[
            "candidate"
        ]
        == "C10f"
    ]

    pass5000 = bool(
        len(
            row5000
        )
        == 1
        and int(
            row5000.iloc[
                0
            ][
                "rank"
            ]
        )
        == 1
    )

    # 8563: C10f must share the best mean rank.
    j = pd.read_csv(
        J_RANK
    )

    j8563 = j[
        j[
            "global_index"
        ]
        == 8563
    ]

    best_rank8563 = float(
        j8563[
            "mean_rank"
        ].min()
    )

    c10f8563 = j8563[
        j8563[
            "candidate"
        ]
        == "C10f"
    ]

    pass8563 = bool(
        len(
            c10f8563
        )
        == 1
        and np.isclose(
            float(
                c10f8563.iloc[
                    0
                ][
                    "mean_rank"
                ]
            ),
            best_rank8563,
        )
    )

    print(
        "5000 C10f one-sided rank #1 =",
        pass5000,
    )

    print(
        "8563 C10f shares best local rank =",
        pass8563,
    )

    print()
    print(
        special[
            [
                "global_index",
                "Mach",
                "alpha",
                "cr_final",
                "ci_final",
                "C10_validation_residual",
                "continuity_delta",
            ]
        ]
        .to_string(
            index=False
        )
    )

    if not pass5000:
        failures.append(
            "Point 5000 C10f selection not confirmed."
        )

    if not pass8563:
        failures.append(
            "Point 8563 C10f selection not confirmed."
        )

    # ======================================================
    # Status
    # ======================================================

    status = (
        "PASS"
        if not failures
        else "FAIL"
    )

    summary = {
        "stage":
            "C10l_final_global_spectral_audit",

        "status":
            status,

        "n_total":
            n_total,

        "branch_A":
            n_A,

        "branch_B":
            n_B,

        "validation_classes":
            {
                str(k):
                    int(v)
                for k, v in (
                    counts.items()
                )
            },

        "n_universal_threshold_pass":
            threshold_pass,

        "n_continuity_conditioned":
            2,

        "max_delta_c_from_C9":
            max_delta,

        "p95_delta_c_from_C9":
            p95_delta,

        "p99_delta_c_from_C9":
            p99_delta,

        "n_continuity_tests":
            int(
                len(
                    continuity
                )
            ),

        "n_changed_point_continuity_tests":
            int(
                len(
                    changed
                )
            ),

        "n_continuity_regressions":
            int(
                len(
                    regression
                )
            ),

        "sonic_test_counts":
            {
                str(k):
                    int(v)
                for k, v in (
                    sonic_counts.items()
                )
            },

        "n_sonic_regressions":
            int(
                len(
                    sonic_bad
                )
            ),

        "max_delta_c_at_M1":
            sonic_max_delta,

        "terminal_B_points":
            int(
                len(
                    terminal_B
                )
            ),

        "terminal_B_changed_points":
            int(
                len(
                    terminal_changed
                )
            ),

        "terminal_B_continuity_regressions":
            int(
                len(
                    terminal_bad
                )
            ),

        "special_5000_C10f_confirmed":
            pass5000,

        "special_8563_C10f_confirmed":
            pass8563,

        "failures":
            failures,
    }

    (
        OUTDIR
        / "C10L_STATUS.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n"
    )

    pd.DataFrame(
        [
            summary
        ]
    ).to_csv(
        OUTDIR
        / "C10L_SUMMARY.csv",
        index=False,
    )

    print()
    print(
        "=" * 110
    )

    print(
        "FINAL VERDICT"
    )

    print(
        "=" * 110
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    if failures:

        raise SystemExit(
            2
        )


if __name__ == "__main__":
    main()
