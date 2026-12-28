#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(".")

SRC = (
    ROOT
    / "results/learning/global_pinn"
    / "C18_strict_audit"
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


SEEDS = [
    12345,
    23456,
    34567,
]

BUDGETS = {
    "A": list(
        range(
            25,
            36,
        )
    ),

    "B": list(
        range(
            5,
            21,
        )
    ),
}

EXPECTED_N = {
    "A": 3809,
    "B": 5403,
}


LIMITS = {
    "spectral_rel_mean": 0.02,
    "spectral_rel_max": 0.05,

    "A": {
        "p_mean": 0.01528879,
        "p_p95": 0.02971219,
        "p_max": 0.16429592,
        "overlap_min": 0.99,
    },

    "B": {
        "p_mean": 0.114500,
        "p_p95": 0.198526,
        "p_max": 0.283094,
        "overlap_min": 0.979908,
    },
}


rows = []


for branch in [
    "A",
    "B",
]:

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

            p = (
                SRC
                / run
                / "pointwise.csv"
            )

            if not p.exists():
                raise FileNotFoundError(
                    p
                )

            df = pd.read_csv(
                p,
                low_memory=False,
            )

            if len(df) != EXPECTED_N[
                branch
            ]:
                raise RuntimeError(
                    f"{run}: expected "
                    f"{EXPECTED_N[branch]} "
                    f"full-domain points, "
                    f"got {len(df)}"
                )


            required = [
                "cr_ref",
                "ci_ref",
                "cr_pred",
                "ci_pred",
                "p_rel_l2",
                "overlap",
            ]

            missing = [
                c
                for c in required
                if c not in df.columns
            ]

            if missing:
                raise RuntimeError(
                    f"{run}: missing "
                    f"columns {missing}"
                )


            cr_ref = (
                df[
                    "cr_ref"
                ].to_numpy(
                    dtype=float
                )
            )

            ci_ref = (
                df[
                    "ci_ref"
                ].to_numpy(
                    dtype=float
                )
            )

            cr_pred = (
                df[
                    "cr_pred"
                ].to_numpy(
                    dtype=float
                )
            )

            ci_pred = (
                df[
                    "ci_pred"
                ].to_numpy(
                    dtype=float
                )
            )


            # =================================================
            # NEW SPECTRAL METRIC
            #
            # E_c = |c_pred - c_ref| / |c_ref|
            # =================================================

            denominator = np.hypot(
                cr_ref,
                ci_ref,
            )

            if np.any(
                denominator <= 1.0e-12
            ):
                raise RuntimeError(
                    f"{run}: |c_ref| "
                    "too close to zero"
                )

            spectral_rel = (
                np.hypot(
                    cr_pred - cr_ref,
                    ci_pred - ci_ref,
                )
                / denominator
            )


            spectral_rel_mean = float(
                np.mean(
                    spectral_rel
                )
            )

            spectral_rel_p95 = float(
                np.quantile(
                    spectral_rel,
                    0.95,
                )
            )

            spectral_rel_p99 = float(
                np.quantile(
                    spectral_rel,
                    0.99,
                )
            )

            spectral_rel_max = float(
                np.max(
                    spectral_rel
                )
            )


            # Components still reported.
            cr_abs = np.abs(
                cr_pred
                - cr_ref
            )

            ci_abs = np.abs(
                ci_pred
                - ci_ref
            )


            p = (
                df[
                    "p_rel_l2"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            o = (
                df[
                    "overlap"
                ]
                .to_numpy(
                    dtype=float
                )
            )


            p_mean = float(
                np.nanmean(p)
            )

            p_p95 = float(
                np.nanquantile(
                    p,
                    0.95,
                )
            )

            p_max = float(
                np.nanmax(p)
            )

            overlap_min = float(
                np.nanmin(o)
            )

            n_ci_negative = int(
                np.sum(
                    ci_pred < 0.0
                )
            )


            failures = []


            if not (
                spectral_rel_mean
                < LIMITS[
                    "spectral_rel_mean"
                ]
            ):
                failures.append(
                    "spectral_mean"
                )


            if not (
                spectral_rel_max
                < LIMITS[
                    "spectral_rel_max"
                ]
            ):
                failures.append(
                    "spectral_max"
                )


            modal = LIMITS[
                branch
            ]


            if p_mean > modal[
                "p_mean"
            ]:
                failures.append(
                    "p_mean"
                )


            if p_p95 > modal[
                "p_p95"
            ]:
                failures.append(
                    "p95"
                )


            if p_max > modal[
                "p_max"
            ]:
                failures.append(
                    "pmax"
                )


            if branch == "A":

                if not (
                    overlap_min
                    > modal[
                        "overlap_min"
                    ]
                ):
                    failures.append(
                        "overlap"
                    )

                if (
                    n_ci_negative
                    != 0
                ):
                    failures.append(
                        "ci_negative"
                    )

            else:

                if (
                    overlap_min
                    < modal[
                        "overlap_min"
                    ]
                ):
                    failures.append(
                        "overlap"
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

                    "spectral_rel_mean":
                        spectral_rel_mean,

                    "spectral_rel_p95":
                        spectral_rel_p95,

                    "spectral_rel_p99":
                        spectral_rel_p99,

                    "spectral_rel_max":
                        spectral_rel_max,

                    "cr_mae":
                        float(
                            np.mean(
                                cr_abs
                            )
                        ),

                    "cr_max_abs":
                        float(
                            np.max(
                                cr_abs
                            )
                        ),

                    "ci_mae":
                        float(
                            np.mean(
                                ci_abs
                            )
                        ),

                    "ci_max_abs":
                        float(
                            np.max(
                                ci_abs
                            )
                        ),

                    "p_rel_l2_mean":
                        p_mean,

                    "p_rel_l2_p95":
                        p_p95,

                    "p_rel_l2_max":
                        p_max,

                    "overlap_min":
                        overlap_min,

                    "n_ci_negative":
                        n_ci_negative,

                    "pass":
                        len(
                            failures
                        ) == 0,

                    "failures":
                        (
                            "PASS"
                            if not failures
                            else ",".join(
                                failures
                            )
                        ),
                }
            )


runs = pd.DataFrame(
    rows
)


budget_rows = []


for (
    branch,
    budget,
), g in runs.groupby(
    [
        "branch",
        "budget",
    ],
    sort=True,
):

    n_pass = int(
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
                n_pass,

            "robust_pass":
                n_pass == 3,

            "worst_spectral_rel_mean":
                float(
                    g[
                        "spectral_rel_mean"
                    ].max()
                ),

            "worst_spectral_rel_p95":
                float(
                    g[
                        "spectral_rel_p95"
                    ].max()
                ),

            "worst_spectral_rel_p99":
                float(
                    g[
                        "spectral_rel_p99"
                    ].max()
                ),

            "worst_spectral_rel_max":
                float(
                    g[
                        "spectral_rel_max"
                    ].max()
                ),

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

            "max_n_ci_negative":
                int(
                    g[
                        "n_ci_negative"
                    ].max()
                ),
        }
    )


budgets = pd.DataFrame(
    budget_rows
)


final = {}


for branch in [
    "A",
    "B",
]:

    b = (
        budgets[
            (
                budgets[
                    "branch"
                ]
                == branch
            )
            &
            (
                budgets[
                    "robust_pass"
                ]
            )
        ]
        .sort_values(
            "budget"
        )
    )

    final[
        branch
    ] = (
        None
        if len(b) == 0
        else int(
            b.iloc[0][
                "budget"
            ]
        )
    )


runs_path = (
    OUT
    / "C18_PER_SEED_VERDICTS.csv"
)

budget_path = (
    OUT
    / "C18_BUDGET_VERDICTS.csv"
)

decision_path = (
    OUT
    / "C18_FINAL_BUDGET_DECISION.json"
)


runs.to_csv(
    runs_path,
    index=False,
)

budgets.to_csv(
    budget_path,
    index=False,
)


decision = {
    "spectral_metric":
        "|c_pred-c_ref|/|c_ref|",

    "spectral_mean_limit":
        0.02,

    "spectral_pointwise_max_limit":
        0.05,

    "three_seed_requirement":
        "3/3",

    "selected_minimal_robust_budget":
        final,
}


decision_path.write_text(
    json.dumps(
        decision,
        indent=2,
    )
    + "\n"
)


print()
print("=" * 150)
print(
    "C18 — PER-SEED STRICT VERDICTS"
)
print("=" * 150)

print(
    runs[
        [
            "branch",
            "budget",
            "seed",
            "spectral_rel_mean",
            "spectral_rel_p95",
            "spectral_rel_p99",
            "spectral_rel_max",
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
print("=" * 150)
print(
    "C18 — ROBUST VERDICT PER BUDGET"
)
print("=" * 150)

print(
    budgets.to_string(
        index=False
    )
)


print()
print("=" * 150)
print(
    "C18 — FINAL DECISION"
)
print("=" * 150)

print(
    "N_A =",
    final["A"],
)

print(
    "N_B =",
    final["B"],
)


print()
print(
    "Saved:"
)

print(
    runs_path
)

print(
    budget_path
)

print(
    decision_path
)
