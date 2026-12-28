#!/usr/bin/env python3

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


ROOT = Path(".")

RESULTS = (
    ROOT
    / "results/learning/global_pinn"
    / "C16_v5_full_domain_results"
)

LOGS = (
    ROOT
    / "results/logs"
)

ENV = (
    RESULTS
    / "C16_FINAL_JOB_IDS.env"
)

SEEDS = [
    12345,
    23456,
    34567,
]

TASKS = {
    0: {
        "branch": "A",
        "budget": 30,
        "seed": 12345,
        "n": 3809,
    },
    1: {
        "branch": "A",
        "budget": 30,
        "seed": 23456,
        "n": 3809,
    },
    2: {
        "branch": "A",
        "budget": 30,
        "seed": 34567,
        "n": 3809,
    },
    3: {
        "branch": "B",
        "budget": 9,
        "seed": 12345,
        "n": 5403,
    },
    4: {
        "branch": "B",
        "budget": 9,
        "seed": 23456,
        "n": 5403,
    },
    5: {
        "branch": "B",
        "budget": 9,
        "seed": 34567,
        "n": 5403,
    },
}


# ============================================================
# Recover final Slurm job ID
# ============================================================

if not ENV.exists():
    raise FileNotFoundError(
        ENV
    )

text = ENV.read_text()

m = re.search(
    r'C16_FINAL_JOBID="([^"]+)"',
    text,
)

if not m:
    raise RuntimeError(
        f"Cannot recover C16_FINAL_JOBID "
        f"from {ENV}"
    )

JOBID = m.group(1)

print(
    f"C16 FINAL JOBID = {JOBID}"
)


# ============================================================
# Generic table parser
# ============================================================

def parse_table(
    path,
    section,
):

    lines = path.read_text(
        errors="replace"
    ).splitlines()

    start = None

    for i, line in enumerate(lines):

        if line.strip() == section:
            start = i
            break

    if start is None:
        raise RuntimeError(
            f"{path}: section {section} "
            "not found"
        )

    header = None
    rows = []

    for line in lines[
        start + 1:
    ]:

        s = line.strip()

        if not s:
            continue

        if set(s) == {"="}:
            continue

        if s.startswith("{"):
            break

        if (
            header is None
            and s.startswith("branch ")
        ):
            header = s.split()
            continue

        if header is None:
            continue

        values = s.split()

        if len(values) != len(header):
            break

        rows.append(
            dict(
                zip(
                    header,
                    values,
                )
            )
        )

        if section == "GLOBAL":
            break

    if header is None:
        raise RuntimeError(
            f"{path}: header missing "
            f"in {section}"
        )

    if not rows:
        raise RuntimeError(
            f"{path}: no rows "
            f"in {section}"
        )

    return rows


# ============================================================
# Parse 6 runs
# ============================================================

global_rows = []
regional_rows = []


for task, spec in TASKS.items():

    branch = spec["branch"]
    budget = spec["budget"]
    seed = spec["seed"]
    expected_n = spec["n"]

    log = (
        LOGS
        / (
            f"C16_FINAL_"
            f"{JOBID}_{task}.out"
        )
    )

    if not log.exists():
        raise FileNotFoundError(
            log
        )

    g = parse_table(
        log,
        "GLOBAL",
    )[0]

    if g["branch"] != branch:
        raise RuntimeError(
            f"{log}: expected branch "
            f"{branch}, got {g['branch']}"
        )

    if int(g["budget"]) != budget:
        raise RuntimeError(
            f"{log}: expected budget "
            f"{budget}, got {g['budget']}"
        )

    if int(g["seed"]) != seed:
        raise RuntimeError(
            f"{log}: expected seed "
            f"{seed}, got {g['seed']}"
        )

    if int(g["n_eval"]) != expected_n:
        raise RuntimeError(
            f"{log}: NOT FULL DOMAIN: "
            f"expected {expected_n}, "
            f"got {g['n_eval']}"
        )

    global_rows.append(
        {
            "reference":
                "C11_classical",

            "branch":
                branch,

            "pressure_parity":
                (
                    "odd_sinuous"
                    if branch == "A"
                    else "even_varicose"
                ),

            "anchor_budget":
                budget,

            "seed":
                seed,

            "n_eval":
                expected_n,

            # ------------------------
            # Spectrum
            # ------------------------

            "cr_mae":
                float(
                    g["cr_mae"]
                ),

            "cr_max_abs":
                float(
                    g["cr_max_abs"]
                ),

            "ci_mae":
                float(
                    g["ci_mae"]
                ),

            "ci_max_abs":
                float(
                    g["ci_max_abs"]
                ),

            "n_ci_negative":
                int(
                    g[
                        "n_ci_negative"
                    ]
                ),

            "fraction_ci_negative":
                int(
                    g[
                        "n_ci_negative"
                    ]
                )
                / expected_n,

            # ------------------------
            # Gauge-fixed modal error
            # ------------------------

            "p_gauge_rel_l2_mean":
                float(
                    g[
                        "p_gauge_rel_l2_mean"
                    ]
                ),

            "p_gauge_rel_l2_p95":
                float(
                    g[
                        "p_gauge_rel_l2_p95"
                    ]
                ),

            "p_gauge_rel_l2_max":
                float(
                    g[
                        "p_gauge_rel_l2_max"
                    ]
                ),

            # ------------------------
            # Phase-invariant modal error
            # PRIMARY modal metric
            # ------------------------

            "p_rel_l2_mean":
                float(
                    g[
                        "p_rel_l2_mean"
                    ]
                ),

            "p_rel_l2_p50":
                float(
                    g[
                        "p_rel_l2_p50"
                    ]
                ),

            "p_rel_l2_p95":
                float(
                    g[
                        "p_rel_l2_p95"
                    ]
                ),

            "p_rel_l2_p99":
                float(
                    g[
                        "p_rel_l2_p99"
                    ]
                ),

            "p_rel_l2_max":
                float(
                    g[
                        "p_rel_l2_max"
                    ]
                ),

            # ------------------------
            # Normalized modal overlap
            # ------------------------

            "overlap_mean":
                float(
                    g[
                        "overlap_mean"
                    ]
                ),

            "overlap_p05":
                float(
                    g[
                        "overlap_p05"
                    ]
                ),

            "overlap_p01":
                float(
                    g[
                        "overlap_p01"
                    ]
                ),

            "overlap_min":
                float(
                    g[
                        "overlap_min"
                    ]
                ),

            "max_gauge_abs_error":
                float(
                    g[
                        "max_gauge_abs_error"
                    ]
                ),

            "source_log":
                str(log),
        }
    )


    # --------------------------------------------------------
    # Regional metrics
    # --------------------------------------------------------

    regions = parse_table(
        log,
        "REGIONS",
    )

    for r in regions:

        regional_rows.append(
            {
                "reference":
                    "C11_classical",

                "branch":
                    branch,

                "anchor_budget":
                    budget,

                "seed":
                    seed,

                "region":
                    r["region"],

                "n_eval":
                    int(
                        r[
                            "n_eval"
                        ]
                    ),

                "cr_mae":
                    float(
                        r[
                            "cr_mae"
                        ]
                    ),

                "ci_mae":
                    float(
                        r[
                            "ci_mae"
                        ]
                    ),

                "p_rel_l2_mean":
                    float(
                        r[
                            "p_rel_l2_mean"
                        ]
                    ),

                "p_rel_l2_p95":
                    float(
                        r[
                            "p_rel_l2_p95"
                        ]
                    ),

                "p_rel_l2_max":
                    float(
                        r[
                            "p_rel_l2_max"
                        ]
                    ),

                "overlap_p05":
                    float(
                        r[
                            "overlap_p05"
                        ]
                    ),

                "overlap_min":
                    float(
                        r[
                            "overlap_min"
                        ]
                    ),
            }
        )


runs = pd.DataFrame(
    global_rows
).sort_values(
    [
        "branch",
        "seed",
    ]
).reset_index(
    drop=True
)

regions = pd.DataFrame(
    regional_rows
).sort_values(
    [
        "branch",
        "region",
        "seed",
    ]
).reset_index(
    drop=True
)


# ============================================================
# Three-seed branch aggregation
# ============================================================

ERROR_METRICS = [
    "cr_mae",
    "cr_max_abs",
    "ci_mae",
    "ci_max_abs",

    "fraction_ci_negative",

    "p_gauge_rel_l2_mean",
    "p_gauge_rel_l2_p95",
    "p_gauge_rel_l2_max",

    "p_rel_l2_mean",
    "p_rel_l2_p50",
    "p_rel_l2_p95",
    "p_rel_l2_p99",
    "p_rel_l2_max",
]

OVERLAP_METRICS = [
    "overlap_mean",
    "overlap_p05",
    "overlap_p01",
    "overlap_min",
]


summary_rows = []


for branch, g in runs.groupby(
    "branch",
    sort=True,
):

    if len(g) != 3:
        raise RuntimeError(
            f"{branch}: expected 3 seeds, "
            f"got {len(g)}"
        )

    row = {
        "reference":
            "C11_classical",

        "branch":
            branch,

        "pressure_parity":
            g[
                "pressure_parity"
            ].iloc[0],

        "anchor_budget":
            int(
                g[
                    "anchor_budget"
                ].iloc[0]
            ),

        "n_eval":
            int(
                g[
                    "n_eval"
                ].iloc[0]
            ),

        "n_seeds":
            3,

        "n_ci_negative_mean3":
            float(
                g[
                    "n_ci_negative"
                ].mean()
            ),

        "n_ci_negative_max_seed":
            int(
                g[
                    "n_ci_negative"
                ].max()
            ),
    }


    # Error metrics:
    # worst = MAX
    for metric in ERROR_METRICS:

        v = (
            g[metric]
            .to_numpy(
                dtype=float
            )
        )

        row[
            f"{metric}_mean3"
        ] = float(
            np.mean(v)
        )

        row[
            f"{metric}_std3"
        ] = float(
            np.std(
                v,
                ddof=1,
            )
        )

        row[
            f"{metric}_best_seed"
        ] = float(
            np.min(v)
        )

        row[
            f"{metric}_worst_seed"
        ] = float(
            np.max(v)
        )


    # Overlap:
    # worst = MIN
    for metric in OVERLAP_METRICS:

        v = (
            g[metric]
            .to_numpy(
                dtype=float
            )
        )

        row[
            f"{metric}_mean3"
        ] = float(
            np.mean(v)
        )

        row[
            f"{metric}_std3"
        ] = float(
            np.std(
                v,
                ddof=1,
            )
        )

        row[
            f"{metric}_best_seed"
        ] = float(
            np.max(v)
        )

        row[
            f"{metric}_worst_seed"
        ] = float(
            np.min(v)
        )


    summary_rows.append(
        row
    )


summary = pd.DataFrame(
    summary_rows
)


# ============================================================
# Regional aggregation across seeds
# ============================================================

REGION_ERROR_METRICS = [
    "cr_mae",
    "ci_mae",
    "p_rel_l2_mean",
    "p_rel_l2_p95",
    "p_rel_l2_max",
]

REGION_OVERLAP_METRICS = [
    "overlap_p05",
    "overlap_min",
]


regional_summary_rows = []


for (
    branch,
    region,
), g in regions.groupby(
    [
        "branch",
        "region",
    ],
    sort=True,
):

    if len(g) != 3:
        raise RuntimeError(
            f"{branch}/{region}: "
            f"expected 3 seeds, got {len(g)}"
        )

    row = {
        "reference":
            "C11_classical",

        "branch":
            branch,

        "region":
            region,

        "anchor_budget":
            int(
                g[
                    "anchor_budget"
                ].iloc[0]
            ),

        # Regional membership itself
        # does not depend on seed.
        "n_eval":
            int(
                g[
                    "n_eval"
                ].iloc[0]
            ),
    }


    for metric in REGION_ERROR_METRICS:

        v = (
            g[metric]
            .to_numpy(
                dtype=float
            )
        )

        row[
            f"{metric}_mean3"
        ] = float(
            np.mean(v)
        )

        row[
            f"{metric}_std3"
        ] = float(
            np.std(
                v,
                ddof=1,
            )
        )

        row[
            f"{metric}_worst_seed"
        ] = float(
            np.max(v)
        )


    for metric in REGION_OVERLAP_METRICS:

        v = (
            g[metric]
            .to_numpy(
                dtype=float
            )
        )

        row[
            f"{metric}_mean3"
        ] = float(
            np.mean(v)
        )

        row[
            f"{metric}_std3"
        ] = float(
            np.std(
                v,
                ddof=1,
            )
        )

        row[
            f"{metric}_worst_seed"
        ] = float(
            np.min(v)
        )


    regional_summary_rows.append(
        row
    )


regional_summary = pd.DataFrame(
    regional_summary_rows
)


# ============================================================
# Compact final table
# ============================================================

compact_rows = []


for _, r in summary.iterrows():

    compact_rows.append(
        {
            "branch":
                r["branch"],

            "anchors":
                int(
                    r[
                        "anchor_budget"
                    ]
                ),

            "n_C11":
                int(
                    r[
                        "n_eval"
                    ]
                ),

            "cr_MAE_mean3":
                r[
                    "cr_mae_mean3"
                ],

            "cr_MAE_std3":
                r[
                    "cr_mae_std3"
                ],

            "cr_MAE_worst":
                r[
                    "cr_mae_worst_seed"
                ],

            "cr_max_abs_worst":
                r[
                    "cr_max_abs_worst_seed"
                ],

            "ci_MAE_mean3":
                r[
                    "ci_mae_mean3"
                ],

            "ci_MAE_std3":
                r[
                    "ci_mae_std3"
                ],

            "ci_MAE_worst":
                r[
                    "ci_mae_worst_seed"
                ],

            "ci_max_abs_worst":
                r[
                    "ci_max_abs_worst_seed"
                ],

            "mode_L2_mean_mean3":
                r[
                    "p_rel_l2_mean_mean3"
                ],

            "mode_L2_mean_std3":
                r[
                    "p_rel_l2_mean_std3"
                ],

            "mode_L2_P50_mean3":
                r[
                    "p_rel_l2_p50_mean3"
                ],

            "mode_L2_P95_mean3":
                r[
                    "p_rel_l2_p95_mean3"
                ],

            "mode_L2_P95_worst_seed":
                r[
                    "p_rel_l2_p95_worst_seed"
                ],

            "mode_L2_P99_mean3":
                r[
                    "p_rel_l2_p99_mean3"
                ],

            "mode_L2_max_worst":
                r[
                    "p_rel_l2_max_worst_seed"
                ],

            "overlap_mean_mean3":
                r[
                    "overlap_mean_mean3"
                ],

            "overlap_P05_worst":
                r[
                    "overlap_p05_worst_seed"
                ],

            "overlap_min_worst":
                r[
                    "overlap_min_worst_seed"
                ],

            "ci_negative_fraction_mean3":
                r[
                    "fraction_ci_negative_mean3"
                ],

            "ci_negative_fraction_worst":
                r[
                    "fraction_ci_negative_worst_seed"
                ],
        }
    )


compact = pd.DataFrame(
    compact_rows
)


# ============================================================
# Save
# ============================================================

runs_path = (
    RESULTS
    / "C16_FINAL_PER_SEED_VS_C11.csv"
)

summary_path = (
    RESULTS
    / "C16_FINAL_3SEED_SUMMARY_VS_C11.csv"
)

compact_path = (
    RESULTS
    / "C16_FINAL_MAIN_TABLE_VS_C11.csv"
)

regions_path = (
    RESULTS
    / "C16_FINAL_REGIONS_PER_SEED.csv"
)

regional_summary_path = (
    RESULTS
    / "C16_FINAL_REGION_3SEED_SUMMARY.csv"
)


runs.to_csv(
    runs_path,
    index=False,
)

summary.to_csv(
    summary_path,
    index=False,
)

compact.to_csv(
    compact_path,
    index=False,
)

regions.to_csv(
    regions_path,
    index=False,
)

regional_summary.to_csv(
    regional_summary_path,
    index=False,
)


status = {
    "stage":
        "C16_final_full_domain_validation",

    "status":
        "PASS",

    "classical_reference":
        "C11",

    "support": {
        "A": 3809,
        "B": 5403,
    },

    "models": {
        "A": {
            "anchors": 30,
            "pressure_parity":
                "odd_sinuous",
            "architecture":
                "corefactor_core_scale_1",
        },

        "B": {
            "anchors": 9,
            "pressure_parity":
                "even_varicose",
            "architecture":
                "standard_GlobalKHPINN",
        },
    },

    "seeds":
        SEEDS,

    "primary_modal_metric":
        "phase-invariant relative L2",

    "modal_reference":
        (
            "C11 pressure eigenmode "
            "renormalized to p(y=1)=1"
        ),

    "note_on_quantiles":
        (
            "mean3 of P50/P95/P99 is the mean "
            "of the three seed-specific quantiles; "
            "worst_seed is the worst seed-specific "
            "quantile, not a pooled 3-seed quantile."
        ),
}

status_path = (
    RESULTS
    / "C16_FINAL_STATUS.json"
)

status_path.write_text(
    json.dumps(
        status,
        indent=2,
    )
    + "\n"
)


# ============================================================
# Terminal output
# ============================================================

print()
print("=" * 160)
print(
    "C16 — PER-SEED FULL-DOMAIN PINN vs C11"
)
print("=" * 160)

per_seed_cols = [
    "branch",
    "anchor_budget",
    "seed",
    "n_eval",

    "cr_mae",
    "cr_max_abs",

    "ci_mae",
    "ci_max_abs",

    "n_ci_negative",
    "fraction_ci_negative",

    "p_rel_l2_mean",
    "p_rel_l2_p50",
    "p_rel_l2_p95",
    "p_rel_l2_p99",
    "p_rel_l2_max",

    "overlap_mean",
    "overlap_p05",
    "overlap_p01",
    "overlap_min",
]

print(
    runs[
        per_seed_cols
    ].to_string(
        index=False
    )
)


print()
print("=" * 160)
print(
    "C16 — FINAL 3-SEED MAIN TABLE vs C11"
)
print("=" * 160)

print(
    compact.to_string(
        index=False
    )
)


print()
print("=" * 160)
print(
    "C16 — REGIONAL WORST-SEED SUMMARY"
)
print("=" * 160)

regional_cols = [
    "branch",
    "region",
    "n_eval",

    "cr_mae_mean3",
    "cr_mae_worst_seed",

    "ci_mae_mean3",
    "ci_mae_worst_seed",

    "p_rel_l2_mean_mean3",
    "p_rel_l2_mean_worst_seed",

    "p_rel_l2_p95_mean3",
    "p_rel_l2_p95_worst_seed",

    "p_rel_l2_max_worst_seed",

    "overlap_p05_worst_seed",
    "overlap_min_worst_seed",
]

print(
    regional_summary[
        regional_cols
    ].to_string(
        index=False
    )
)


print()
print("=" * 160)
print("SAVED")
print("=" * 160)

for p in [
    runs_path,
    summary_path,
    compact_path,
    regions_path,
    regional_summary_path,
    status_path,
]:
    print(p)
