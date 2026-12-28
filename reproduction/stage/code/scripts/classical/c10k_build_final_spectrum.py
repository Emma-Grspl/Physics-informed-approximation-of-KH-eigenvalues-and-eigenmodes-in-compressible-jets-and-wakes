#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

C10E = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_audit/analysis/"
    / "C10e_spectral_audit_full.csv"
)

C10F = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_refinement/analysis/"
    / "C10f_refinement_full.csv"
)

C10G = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_conditioning/analysis/"
    / "C10g_best_setting_by_point.csv"
)

C10J = (
    ROOT
    / "results/classical/global_v1/"
    / "final_two_audit/"
    / "C10j_candidate_ranking.csv"
)

C10J2 = (
    ROOT
    / "results/classical/global_v1/"
    / "final_two_audit/"
    / "C10j2_point5000_candidate_ranking.csv"
)

OUTDIR = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_final"
)

DIRECT_THRESHOLD = 1e-8

SPECIAL_POINTS = {
    5000:
        "continuity_validated_C10f",

    8563:
        "continuity_validated_C10f",
}


def as_bool(series):

    return (
        series.astype(str)
        .str.lower()
        .eq("true")
    )


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ======================================================
    # C10e = complete original C9 table + global audit
    # ======================================================

    base = pd.read_csv(
        C10E
    )

    if len(base) != 8750:

        raise RuntimeError(
            f"Expected 8750 C10e rows, "
            f"got {len(base)}."
        )

    if base[
        "global_index"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate global_index in C10e."
        )

    base[
        "direct_certified_bool"
    ] = as_bool(
        base[
            "direct_certified"
        ]
    )

    base = base.rename(
        columns={
            "cr":
                "cr_C9",

            "ci":
                "ci_C9",

            "residual_norm":
                "residual_C9_final_settings",
        }
    )

    # ======================================================
    # C10f candidates
    # ======================================================

    f = pd.read_csv(
        C10F
    )

    if len(f) != 1561:

        raise RuntimeError(
            f"Expected 1561 C10f rows, "
            f"got {len(f)}."
        )

    f[
        "C10f_certified_bool"
    ] = as_bool(
        f[
            "final_certified"
        ]
    )

    f[
        "C10f_strict_bool"
    ] = as_bool(
        f[
            "strict_refined"
        ]
    )

    fcols = [
        "global_index",
        "cr_refined",
        "ci_refined",
        "residual_refined",
        "correction_norm",
        "attempt",
        "preferred_parity",
        "C10f_certified_bool",
        "C10f_strict_bool",
    ]

    f = f[
        fcols
    ].rename(
        columns={
            "cr_refined":
                "cr_C10f",

            "ci_refined":
                "ci_C10f",

            "residual_refined":
                "residual_C10f",

            "correction_norm":
                "correction_C10f",

            "attempt":
                "C10f_attempt",

            "preferred_parity":
                "C10f_parity",
        }
    )

    base = base.merge(
        f,
        on="global_index",
        how="left",
        validate="one_to_one",
    )

    # ======================================================
    # C10g alternative matching certification
    # ======================================================

    g = pd.read_csv(
        C10G
    )

    if len(g) != 130:

        raise RuntimeError(
            f"Expected 130 C10g rows, "
            f"got {len(g)}."
        )

    gcols = [
        "global_index",
        "setting",
        "residual_norm",
        "baseline_residual",
        "improvement_factor",
    ]

    g = g[
        gcols
    ].rename(
        columns={
            "setting":
                "C10g_setting",

            "residual_norm":
                "residual_C10g_best",

            "baseline_residual":
                "residual_C10g_baseline",

            "improvement_factor":
                "C10g_improvement_factor",
        }
    )

    base = base.merge(
        g,
        on="global_index",
        how="left",
        validate="one_to_one",
    )

    # ======================================================
    # Final eigenvalues
    #
    # All 1561 points selected for C10f use their C10f
    # candidate. The validation mechanism is stored
    # separately below.
    # ======================================================

    has_C10f = (
        np.isfinite(
            pd.to_numeric(
                base[
                    "cr_C10f"
                ],
                errors="coerce",
            )
        )
        &
        np.isfinite(
            pd.to_numeric(
                base[
                    "ci_C10f"
                ],
                errors="coerce",
            )
        )
    )

    if int(
        has_C10f.sum()
    ) != 1561:

        raise RuntimeError(
            "Expected exactly 1561 finite "
            "C10f candidate roots."
        )

    base[
        "cr_final"
    ] = np.where(
        has_C10f,
        base[
            "cr_C10f"
        ],
        base[
            "cr_C9"
        ],
    )

    base[
        "ci_final"
    ] = np.where(
        has_C10f,
        base[
            "ci_C10f"
        ],
        base[
            "ci_C9"
        ],
    )

    base[
        "delta_cr_from_C9"
    ] = (
        base[
            "cr_final"
        ]
        - base[
            "cr_C9"
        ]
    )

    base[
        "delta_ci_from_C9"
    ] = (
        base[
            "ci_final"
        ]
        - base[
            "ci_C9"
        ]
    )

    base[
        "delta_c_from_C9"
    ] = np.hypot(
        base[
            "delta_cr_from_C9"
        ],
        base[
            "delta_ci_from_C9"
        ],
    )

    base[
        "omega_i_final"
    ] = (
        base[
            "alpha"
        ]
        * base[
            "ci_final"
        ]
    )

    # ======================================================
    # Certification categories
    # ======================================================

    base[
        "C10_validation_class"
    ] = "UNDECIDED"

    base[
        "C10_threshold_pass"
    ] = False

    base[
        "C10_validation_residual"
    ] = np.nan

    # ------------------------------------------
    # 1) Directly certified C9 roots
    # ------------------------------------------

    mask = base[
        "direct_certified_bool"
    ]

    base.loc[
        mask,
        "C10_validation_class",
    ] = "C9_direct"

    base.loc[
        mask,
        "C10_threshold_pass",
    ] = True

    base.loc[
        mask,
        "C10_validation_residual",
    ] = base.loc[
        mask,
        "residual_C9_final_settings",
    ]

    # ------------------------------------------
    # 2) C10f directly certified correction
    # ------------------------------------------

    mask = (
        (~base[
            "direct_certified_bool"
        ])
        &
        base[
            "C10f_certified_bool"
        ].fillna(
            False
        )
    )

    base.loc[
        mask,
        "C10_validation_class",
    ] = "C10f_primary"

    base.loc[
        mask,
        "C10_threshold_pass",
    ] = True

    base.loc[
        mask,
        "C10_validation_residual",
    ] = base.loc[
        mask,
        "residual_C10f",
    ]

    # ------------------------------------------
    # 3) C10g alternate matching certification
    # ------------------------------------------

    gpass = (
        pd.to_numeric(
            base[
                "residual_C10g_best"
            ],
            errors="coerce",
        )
        <= DIRECT_THRESHOLD
    )

    mask = (
        base[
            "C10_validation_class"
        ].eq(
            "UNDECIDED"
        )
        &
        gpass
    )

    base.loc[
        mask,
        "C10_validation_class",
    ] = "C10g_alt_matching"

    base.loc[
        mask,
        "C10_threshold_pass",
    ] = True

    base.loc[
        mask,
        "C10_validation_residual",
    ] = base.loc[
        mask,
        "residual_C10g_best",
    ]

    # ------------------------------------------
    # 4) Final two: local branch continuity
    # ------------------------------------------

    for idx in [
        5000,
        8563,
    ]:

        mask = (
            base[
                "global_index"
            ]
            == idx
        )

        if int(
            mask.sum()
        ) != 1:

            raise RuntimeError(
                f"Cannot locate special "
                f"point {idx}."
            )

        base.loc[
            mask,
            "C10_validation_class",
        ] = (
            "C10f_continuity_conditioned"
        )

        # Deliberately FALSE:
        # these points do NOT satisfy the universal
        # 1e-8 residual condition.
        base.loc[
            mask,
            "C10_threshold_pass",
        ] = False

        base.loc[
            mask,
            "C10_validation_residual",
        ] = base.loc[
            mask,
            "residual_C10g_best",
        ]

    # ======================================================
    # Check exact accounting
    # ======================================================

    counts = (
        base[
            "C10_validation_class"
        ]
        .value_counts()
        .to_dict()
    )

    expected = {
        "C9_direct":
            7189,

        "C10f_primary":
            1431,

        "C10g_alt_matching":
            128,

        "C10f_continuity_conditioned":
            2,
    }

    if counts != expected:

        raise RuntimeError(
            "Unexpected validation accounting.\n"
            f"Observed: {counts}\n"
            f"Expected: {expected}"
        )

    if (
        base[
            "C10_validation_class"
        ]
        .eq(
            "UNDECIDED"
        )
        .any()
    ):

        raise RuntimeError(
            "Undecided roots remain."
        )

    # ======================================================
    # Explicit local-continuity metadata for final two
    # ======================================================

    j2 = pd.read_csv(
        C10J2
    )

    j2 = j2[
        j2[
            "candidate"
        ].eq(
            "C10f"
        )
    ].iloc[0]

    j = pd.read_csv(
        C10J
    )

    j = j[
        (
            j[
                "global_index"
            ]
            == 8563
        )
        &
        j[
            "candidate"
        ].eq(
            "C10f"
        )
    ].iloc[0]

    base[
        "continuity_delta"
    ] = np.nan

    base.loc[
        base[
            "global_index"
        ]
        == 5000,
        "continuity_delta",
    ] = float(
        j2[
            "delta_to_consensus"
        ]
    )

    base.loc[
        base[
            "global_index"
        ]
        == 8563,
        "continuity_delta",
    ] = float(
        j[
            "delta_to_2D_plane"
        ]
    )

    # ======================================================
    # Physical/structural sanity
    # ======================================================

    if not np.all(
        np.isfinite(
            base[
                "cr_final"
            ]
        )
    ):
        raise RuntimeError(
            "Non-finite cr_final."
        )

    if not np.all(
        np.isfinite(
            base[
                "ci_final"
            ]
        )
    ):
        raise RuntimeError(
            "Non-finite ci_final."
        )

    if not (
        base[
            "ci_final"
        ]
        > 0.0
    ).all():

        raise RuntimeError(
            "Non-positive final ci found."
        )

    coord_duplicates = (
        base.duplicated(
            subset=[
                "branch",
                "Mach",
                "alpha",
            ]
        )
    )

    if coord_duplicates.any():

        raise RuntimeError(
            "Duplicate (branch,Mach,alpha)."
        )

    # ======================================================
    # Outputs
    # ======================================================

    allfile = (
        OUTDIR
        / "C10_spectrum_all.csv"
    )

    base.to_csv(
        allfile,
        index=False,
    )

    for branch in [
        "A",
        "B",
    ]:

        base[
            base[
                "branch"
            ].eq(
                branch
            )
        ].to_csv(
            OUTDIR
            / (
                f"C10_spectrum_branch"
                f"{branch}.csv"
            ),
            index=False,
        )

    status = {
        "stage":
            "C10k_final_spectral_assembly",

        "status":
            "ASSEMBLED_PENDING_FINAL_AUDIT",

        "n_total":
            int(
                len(base)
            ),

        "branch_A":
            int(
                (
                    base[
                        "branch"
                    ]
                    == "A"
                ).sum()
            ),

        "branch_B":
            int(
                (
                    base[
                        "branch"
                    ]
                    == "B"
                ).sum()
            ),

        "validation_classes":
            {
                k:
                    int(v)
                for k, v in (
                    counts.items()
                )
            },

        "n_universal_residual_pass":
            int(
                base[
                    "C10_threshold_pass"
                ].sum()
            ),

        "n_continuity_conditioned":
            2,

        "continuity_conditioned_indices":
            [
                5000,
                8563,
            ],

        "max_delta_c_from_C9":
            float(
                base[
                    "delta_c_from_C9"
                ].max()
            ),

        "median_delta_c_from_C9":
            float(
                base[
                    "delta_c_from_C9"
                ].median()
            ),
    }

    (
        OUTDIR
        / "C10K_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print(
        "=" * 100
    )

    print(
        "C10 FINAL SPECTRUM ASSEMBLED"
    )

    print(
        "=" * 100
    )

    print(
        "rows:",
        len(base),
    )

    print(
        "A:",
        (
            base[
                "branch"
            ]
            == "A"
        ).sum(),
    )

    print(
        "B:",
        (
            base[
                "branch"
            ]
            == "B"
        ).sum(),
    )

    print()

    print(
        base[
            "C10_validation_class"
        ].value_counts()
    )

    print()

    print(
        "universal threshold pass:",
        int(
            base[
                "C10_threshold_pass"
            ].sum()
        ),
        "/",
        len(base),
    )

    print(
        "continuity-conditioned:",
        2,
    )

    print()

    print(
        "max |delta c from C9|:",
        float(
            base[
                "delta_c_from_C9"
            ].max()
        ),
    )

    print()

    print(
        "FINAL TWO:"
    )

    cols = [
        "global_index",
        "branch",
        "Mach",
        "alpha",
        "cr_C9",
        "ci_C9",
        "cr_final",
        "ci_final",
        "delta_c_from_C9",
        "C10_validation_class",
        "C10_validation_residual",
        "continuity_delta",
    ]

    print(
        base[
            base[
                "global_index"
            ].isin(
                [
                    5000,
                    8563,
                ]
            )
        ][cols]
        .to_string(
            index=False
        )
    )

    print()

    print(
        json.dumps(
            status,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
