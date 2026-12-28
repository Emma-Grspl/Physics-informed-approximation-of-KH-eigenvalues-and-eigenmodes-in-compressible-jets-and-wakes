#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(".")

SRC = (
    ROOT
    / "results/learning/global_pinn"
    / "C18_strict_audit_v3"
)

OUT = (
    ROOT
    / "results/learning/global_pinn"
    / "C18_strict_budget_sweep"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# FROZEN C18 V3 PROTOCOL
# ============================================================

SEEDS = [
    12345,
    23456,
    34567,
]

BUDGETS = {
    "A": list(
        range(25, 36)
    ),

    "B": list(
        range(5, 21)
    ),
}

EXPECTED_N = {
    "A": 3809,
    "B": 5403,
}


# ------------------------------------------------------------
# NEW SPECTRAL GATE
#
# E_c = |c_pred - c_ref| / |c_ref|
#
# For EVERY seed:
#   mean(E_c) < 2%
#   max(E_c)  < 5%
# ------------------------------------------------------------

SPECTRAL_MEAN_LIMIT = 0.02
SPECTRAL_MAX_LIMIT = 0.05


# ------------------------------------------------------------
# Previously frozen modal / diagnostic gates
# ------------------------------------------------------------

MODAL_LIMITS = {

    "A": {
        "p_mean_max":
            0.01528879,

        "p_p95_max":
            0.02971219,

        "p_max_max":
            0.16429592,

        "overlap_min":
            0.99,

        "overlap_strict":
            True,

        "require_zero_negative_ci":
            True,
    },

    "B": {
        "p_mean_max":
            0.114500,

        "p_p95_max":
            0.198526,

        "p_max_max":
            0.283094,

        "overlap_min":
            0.979908,

        "overlap_strict":
            False,

        "require_zero_negative_ci":
            False,
    },
}


# ============================================================
# 1) VERIFY ALL 81 EXPECTED POINTWISE FILES
# ============================================================

expected_runs = []


for branch in ["A", "B"]:

    for budget in BUDGETS[branch]:

        for seed in SEEDS:

            run = (
                f"{branch}_"
                f"N{budget:03d}_"
                f"seed{seed}_"
                "steps10000"
            )

            p = (
                SRC
                / run
                / "pointwise.csv"
            )

            expected_runs.append(
                {
                    "branch":
                        branch,

                    "budget":
                        budget,

                    "seed":
                        seed,

                    "run":
                        run,

                    "path":
                        p,

                    "exists":
                        p.exists(),
                }
            )


check = pd.DataFrame(
    expected_runs
)


missing = (
    check[
        ~check["exists"]
    ]
    .copy()
)


print()
print("=" * 160)
print("C18 V3 — INPUT CHECK")
print("=" * 160)

print(
    f"Expected pointwise files : "
    f"{len(check)}"
)

print(
    f"Found                    : "
    f"{int(check['exists'].sum())}"
)

print(
    f"Missing                  : "
    f"{len(missing)}"
)


if len(missing):

    print()
    print(
        "MISSING RUNS:"
    )

    print(
        missing[
            [
                "branch",
                "budget",
                "seed",
                "run",
                "path",
            ]
        ].to_string(
            index=False
        )
    )

    missing.to_csv(
        OUT
        / "C18_V3_MISSING_RUNS.csv",
        index=False,
    )

    print()
    print(
        "Aggregation not performed "
        "because the V3 campaign is incomplete."
    )

    print(
        "This is not a Python failure."
    )

    raise SystemExit(0)


print()
print(
    "INPUT CHECK: PASS — "
    "81/81 pointwise files present"
)


# ============================================================
# 2) PER-SEED ANALYSIS
# ============================================================

rows = []


for branch in ["A", "B"]:

    limits = (
        MODAL_LIMITS[
            branch
        ]
    )

    for budget in BUDGETS[
        branch
    ]:

        for seed in SEEDS:

            run = (
                f"{branch}_"
                f"N{budget:03d}_"
                f"seed{seed}_"
                "steps10000"
            )

            path = (
                SRC
                / run
                / "pointwise.csv"
            )


            df = pd.read_csv(
                path,
                low_memory=False,
            )


            # ------------------------------------------------
            # Full-domain size
            # ------------------------------------------------

            if len(df) != EXPECTED_N[
                branch
            ]:

                raise RuntimeError(
                    f"{run}: "
                    f"expected n={EXPECTED_N[branch]}, "
                    f"got n={len(df)}"
                )


            required = {
                "global_index",
                "Mach",
                "alpha",
                "cr_ref",
                "ci_ref",
                "cr_pred",
                "ci_pred",
                "p_rel_l2",
                "overlap",
            }


            missing_cols = (
                required
                - set(df.columns)
            )


            if missing_cols:

                raise RuntimeError(
                    f"{run}: "
                    "missing columns: "
                    f"{sorted(missing_cols)}"
                )


            # ------------------------------------------------
            # Arrays
            # ------------------------------------------------

            gid = (
                df[
                    "global_index"
                ]
                .to_numpy(
                    dtype=int
                )
            )

            mach = (
                df[
                    "Mach"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            alpha = (
                df[
                    "alpha"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            cr_ref = (
                df[
                    "cr_ref"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            ci_ref = (
                df[
                    "ci_ref"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            cr_pred = (
                df[
                    "cr_pred"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            ci_pred = (
                df[
                    "ci_pred"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            p_err = (
                df[
                    "p_rel_l2"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            overlap = (
                df[
                    "overlap"
                ]
                .to_numpy(
                    dtype=float
                )
            )


            arrays = {
                "Mach":
                    mach,

                "alpha":
                    alpha,

                "cr_ref":
                    cr_ref,

                "ci_ref":
                    ci_ref,

                "cr_pred":
                    cr_pred,

                "ci_pred":
                    ci_pred,

                "p_rel_l2":
                    p_err,

                "overlap":
                    overlap,
            }


            for name, arr in (
                arrays.items()
            ):

                if not np.all(
                    np.isfinite(arr)
                ):

                    raise RuntimeError(
                        f"{run}: "
                        f"non-finite values "
                        f"in {name}"
                    )


            # =================================================
            # SPECTRAL ERROR
            #
            # E_c = |c_pred-c_ref| / |c_ref|
            # =================================================

            c_ref_abs = (
                np.hypot(
                    cr_ref,
                    ci_ref,
                )
            )


            if np.any(
                c_ref_abs
                <= 1.0e-12
            ):

                raise RuntimeError(
                    f"{run}: "
                    "|c_ref| too close "
                    "to zero"
                )


            spectral_rel = (
                np.hypot(
                    cr_pred - cr_ref,
                    ci_pred - ci_ref,
                )
                /
                c_ref_abs
            )


            spectral_mean = float(
                np.mean(
                    spectral_rel
                )
            )

            spectral_p50 = float(
                np.quantile(
                    spectral_rel,
                    0.50,
                )
            )

            spectral_p95 = float(
                np.quantile(
                    spectral_rel,
                    0.95,
                )
            )

            spectral_p99 = float(
                np.quantile(
                    spectral_rel,
                    0.99,
                )
            )

            spectral_max = float(
                np.max(
                    spectral_rel
                )
            )


            worst_i = int(
                np.argmax(
                    spectral_rel
                )
            )


            n_over_5pct = int(
                np.sum(
                    spectral_rel
                    >= SPECTRAL_MAX_LIMIT
                )
            )

            frac_over_5pct = float(
                n_over_5pct
                / len(df)
            )


            # =================================================
            # COMPONENT ABSOLUTE ERRORS
            # =================================================

            cr_abs_error = np.abs(
                cr_pred
                - cr_ref
            )

            ci_abs_error = np.abs(
                ci_pred
                - ci_ref
            )


            cr_mae = float(
                np.mean(
                    cr_abs_error
                )
            )

            cr_max = float(
                np.max(
                    cr_abs_error
                )
            )

            ci_mae = float(
                np.mean(
                    ci_abs_error
                )
            )

            ci_max = float(
                np.max(
                    ci_abs_error
                )
            )


            # =================================================
            # MODAL METRICS
            # =================================================

            p_mean = float(
                np.mean(
                    p_err
                )
            )

            p_p95 = float(
                np.quantile(
                    p_err,
                    0.95,
                )
            )

            p_max = float(
                np.max(
                    p_err
                )
            )

            overlap_mean = float(
                np.mean(
                    overlap
                )
            )

            overlap_min = float(
                np.min(
                    overlap
                )
            )


            # =================================================
            # NEGATIVE ci
            # =================================================

            negative_mask = (
                ci_pred
                < 0.0
            )

            n_ci_negative = int(
                np.sum(
                    negative_mask
                )
            )

            fraction_ci_negative = float(
                n_ci_negative
                / len(df)
            )

            ci_pred_min = float(
                np.min(
                    ci_pred
                )
            )


            # =================================================
            # STRICT C18 GATES
            # =================================================

            failures = []


            # Spectral mean MUST be < 2%
            if not (
                spectral_mean
                < SPECTRAL_MEAN_LIMIT
            ):

                failures.append(
                    "spectral_mean>=2%"
                )


            # EVERY POINT MUST be < 5%
            if not (
                spectral_max
                < SPECTRAL_MAX_LIMIT
            ):

                failures.append(
                    "spectral_max>=5%"
                )


            # Modal gates
            if (
                p_mean
                > limits[
                    "p_mean_max"
                ]
            ):

                failures.append(
                    "p_mean"
                )


            if (
                p_p95
                > limits[
                    "p_p95_max"
                ]
            ):

                failures.append(
                    "p95"
                )


            if (
                p_max
                > limits[
                    "p_max_max"
                ]
            ):

                failures.append(
                    "pmax"
                )


            if limits[
                "overlap_strict"
            ]:

                if not (
                    overlap_min
                    > limits[
                        "overlap_min"
                    ]
                ):

                    failures.append(
                        "overlap"
                    )

            else:

                if (
                    overlap_min
                    < limits[
                        "overlap_min"
                    ]
                ):

                    failures.append(
                        "overlap"
                    )


            if (
                limits[
                    "require_zero_negative_ci"
                ]
                and
                n_ci_negative != 0
            ):

                failures.append(
                    "ci_negative"
                )


            passed = (
                len(failures)
                == 0
            )


            rows.append(
                {
                    "branch":
                        branch,

                    "budget":
                        budget,

                    "seed":
                        seed,

                    "n_eval":
                        len(df),

                    # Spectral relative
                    "spectral_rel_mean":
                        spectral_mean,

                    "spectral_rel_p50":
                        spectral_p50,

                    "spectral_rel_p95":
                        spectral_p95,

                    "spectral_rel_p99":
                        spectral_p99,

                    "spectral_rel_max":
                        spectral_max,

                    "n_points_ge_5pct":
                        n_over_5pct,

                    "fraction_points_ge_5pct":
                        frac_over_5pct,

                    # Worst spectral location
                    "worst_global_index":
                        int(
                            gid[
                                worst_i
                            ]
                        ),

                    "worst_Mach":
                        float(
                            mach[
                                worst_i
                            ]
                        ),

                    "worst_alpha":
                        float(
                            alpha[
                                worst_i
                            ]
                        ),

                    "worst_cr_ref":
                        float(
                            cr_ref[
                                worst_i
                            ]
                        ),

                    "worst_ci_ref":
                        float(
                            ci_ref[
                                worst_i
                            ]
                        ),

                    "worst_cr_pred":
                        float(
                            cr_pred[
                                worst_i
                            ]
                        ),

                    "worst_ci_pred":
                        float(
                            ci_pred[
                                worst_i
                            ]
                        ),

                    # Spectral components
                    "cr_mae":
                        cr_mae,

                    "cr_max_abs":
                        cr_max,

                    "ci_mae":
                        ci_mae,

                    "ci_max_abs":
                        ci_max,

                    # Modal
                    "p_rel_l2_mean":
                        p_mean,

                    "p_rel_l2_p95":
                        p_p95,

                    "p_rel_l2_max":
                        p_max,

                    "overlap_mean":
                        overlap_mean,

                    "overlap_min":
                        overlap_min,

                    # ci diagnostic
                    "n_ci_negative":
                        n_ci_negative,

                    "fraction_ci_negative":
                        fraction_ci_negative,

                    "ci_pred_min":
                        ci_pred_min,

                    # Verdict
                    "pass":
                        passed,

                    "failures":
                        (
                            "PASS"
                            if passed
                            else ",".join(
                                failures
                            )
                        ),
                }
            )


per_seed = pd.DataFrame(
    rows
)


# ============================================================
# 3) ROBUST 3-SEED VERDICT PER BUDGET
# ============================================================

budget_rows = []


for (
    branch,
    budget,
), g in per_seed.groupby(
    [
        "branch",
        "budget",
    ],
    sort=True,
):

    n_seed_pass = int(
        g[
            "pass"
        ].sum()
    )


    budget_rows.append(
        {
            "branch":
                branch,

            "budget":
                int(
                    budget
                ),

            "n_seed_pass":
                n_seed_pass,

            "robust_pass":
                n_seed_pass == 3,

            # New spectral criterion
            "worst_seed_spectral_mean":
                float(
                    g[
                        "spectral_rel_mean"
                    ].max()
                ),

            "worst_seed_spectral_p95":
                float(
                    g[
                        "spectral_rel_p95"
                    ].max()
                ),

            "worst_seed_spectral_p99":
                float(
                    g[
                        "spectral_rel_p99"
                    ].max()
                ),

            "worst_seed_spectral_max":
                float(
                    g[
                        "spectral_rel_max"
                    ].max()
                ),

            "max_points_ge_5pct":
                int(
                    g[
                        "n_points_ge_5pct"
                    ].max()
                ),

            # Components
            "worst_cr_mae":
                float(
                    g[
                        "cr_mae"
                    ].max()
                ),

            "worst_cr_max_abs":
                float(
                    g[
                        "cr_max_abs"
                    ].max()
                ),

            "worst_ci_mae":
                float(
                    g[
                        "ci_mae"
                    ].max()
                ),

            "worst_ci_max_abs":
                float(
                    g[
                        "ci_max_abs"
                    ].max()
                ),

            # Modal
            "worst_p_mean":
                float(
                    g[
                        "p_rel_l2_mean"
                    ].max()
                ),

            "worst_p95":
                float(
                    g[
                        "p_rel_l2_p95"
                    ].max()
                ),

            "worst_pmax":
                float(
                    g[
                        "p_rel_l2_max"
                    ].max()
                ),

            "worst_overlap_min":
                float(
                    g[
                        "overlap_min"
                    ].min()
                ),

            # ci diagnostic
            "max_n_ci_negative":
                int(
                    g[
                        "n_ci_negative"
                    ].max()
                ),
        }
    )


per_budget = pd.DataFrame(
    budget_rows
)


# ============================================================
# 4) MINIMUM ROBUST BUDGET
# ============================================================

selection = {}


for branch in ["A", "B"]:

    passing = (
        per_budget[
            (
                per_budget[
                    "branch"
                ]
                == branch
            )
            &
            (
                per_budget[
                    "robust_pass"
                ]
            )
        ]
        .sort_values(
            "budget"
        )
    )


    if len(passing):

        selection[
            branch
        ] = int(
            passing.iloc[0][
                "budget"
            ]
        )

    else:

        selection[
            branch
        ] = None


# ============================================================
# 5) SAVE
# ============================================================

per_seed_path = (
    OUT
    / "C18_V3_PER_SEED_VERDICTS.csv"
)

per_budget_path = (
    OUT
    / "C18_V3_BUDGET_VERDICTS.csv"
)

decision_path = (
    OUT
    / "C18_V3_FINAL_BUDGET_DECISION.json"
)


per_seed.to_csv(
    per_seed_path,
    index=False,
)

per_budget.to_csv(
    per_budget_path,
    index=False,
)


decision = {

    "campaign":
        "C18_V3",

    "domain":
        "complete C11 tracked physical support",

    "spectral_metric":
        "|c_pred-c_ref|/|c_ref|",

    "spectral_mean_requirement":
        "< 0.02",

    "spectral_pointwise_requirement":
        "< 0.05 at every evaluated point",

    "three_seed_requirement":
        "3/3 seeds must independently pass",

    "A_budgets_tested":
        BUDGETS["A"],

    "B_budgets_tested":
        BUDGETS["B"],

    "seeds":
        SEEDS,

    "minimal_robust_budget":
        selection,
}


decision_path.write_text(
    json.dumps(
        decision,
        indent=2,
    )
    + "\n"
)


# ============================================================
# 6) PRINT
# ============================================================

pd.set_option(
    "display.max_columns",
    None,
)

pd.set_option(
    "display.width",
    240,
)


print()
print("=" * 180)
print(
    "C18 V3 — PER-SEED VERDICTS"
)
print("=" * 180)

print(
    per_seed[
        [
            "branch",
            "budget",
            "seed",

            "spectral_rel_mean",
            "spectral_rel_p95",
            "spectral_rel_p99",
            "spectral_rel_max",
            "n_points_ge_5pct",

            "cr_mae",
            "cr_max_abs",
            "ci_mae",
            "ci_max_abs",

            "p_rel_l2_mean",
            "p_rel_l2_p95",
            "p_rel_l2_max",
            "overlap_min",

            "n_ci_negative",

            "pass",
            "failures",
        ]
    ].to_string(
        index=False
    )
)


print()
print("=" * 180)
print(
    "C18 V3 — ROBUST 3-SEED VERDICT BY BUDGET"
)
print("=" * 180)

print(
    per_budget[
        [
            "branch",
            "budget",
            "n_seed_pass",
            "robust_pass",

            "worst_seed_spectral_mean",
            "worst_seed_spectral_p95",
            "worst_seed_spectral_p99",
            "worst_seed_spectral_max",
            "max_points_ge_5pct",

            "worst_cr_mae",
            "worst_ci_mae",

            "worst_p_mean",
            "worst_p95",
            "worst_pmax",
            "worst_overlap_min",

            "max_n_ci_negative",
        ]
    ].to_string(
        index=False
    )
)


print()
print("=" * 180)
print(
    "C18 V3 — MINIMUM ROBUST BUDGET"
)
print("=" * 180)

print(
    "N_A =",
    selection["A"],
)

print(
    "N_B =",
    selection["B"],
)


print()
print(
    "Criterion:"
)

print(
    "  mean(|c_pred-c_ref|/|c_ref|) < 2%"
)

print(
    "  max (|c_pred-c_ref|/|c_ref|) < 5%"
)

print(
    "  + previously frozen modal gates"
)

print(
    "  + 3/3 seeds independently PASS"
)


print()
print("=" * 180)
print(
    "SAVED"
)
print("=" * 180)

print(
    per_seed_path
)

print(
    per_budget_path
)

print(
    decision_path
)
