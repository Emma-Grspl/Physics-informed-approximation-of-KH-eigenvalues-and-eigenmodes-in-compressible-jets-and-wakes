#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

ORDER_FILE = (
    ROOT
    / "results/learning/anchor_design/"
    / "C12b/C12B_ANCHOR_ORDER.csv"
)

SPECTRUM_FILE = (
    ROOT
    / "classical_ref/spectral/C11/"
    / "reference_jet_all_full.csv"
)

MODAL_INDEX_FILE = (
    ROOT
    / "classical_ref/modal/C11/"
    / "C11_MODAL_INDEX.csv"
)

OUTDIR = (
    ROOT
    / "assets/anchors/C12d"
)

REPORTDIR = (
    ROOT
    / "results/learning/anchor_design/C12d"
)

BUDGETS = [
    16,
    32,
    48,
    64,
    96,
    128,
]

BRANCHES = [
    "A",
    "B",
]

SCREENING_SEED = 12345

CONFIRMATION_SEEDS = [
    12345,
    23456,
    34567,
]


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def check_coordinate_match(
    merged,
):

    for col in [
        "Mach",
        "alpha",
    ]:

        a = merged[
            f"{col}_order"
        ].to_numpy(
            dtype=float
        )

        b = merged[
            f"{col}_ref"
        ].to_numpy(
            dtype=float
        )

        delta = np.max(
            np.abs(a - b)
        )

        if delta > 1e-12:

            raise RuntimeError(
                f"{col} mismatch: "
                f"max delta={delta}"
            )


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    order = pd.read_csv(
        ORDER_FILE,
        low_memory=False,
    )

    spectrum = pd.read_csv(
        SPECTRUM_FILE,
        low_memory=False,
    )

    modal = pd.read_csv(
        MODAL_INDEX_FILE,
        low_memory=False,
    )

    # ---------------------------------------------------------
    # Global upstream checks
    # ---------------------------------------------------------

    if len(spectrum) != 9212:
        raise RuntimeError(
            f"C11 spectrum has "
            f"{len(spectrum)} rows, expected 9212."
        )

    if len(modal) != 9212:
        raise RuntimeError(
            f"C11 modal index has "
            f"{len(modal)} rows, expected 9212."
        )

    if spectrum[
        "global_index"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate spectral global_index."
        )

    if modal[
        "global_index"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate modal global_index."
        )

    if set(
        spectrum[
            "global_index"
        ].astype(int)
    ) != set(
        modal[
            "global_index"
        ].astype(int)
    ):
        raise RuntimeError(
            "C11 spectral/modal IDs differ."
        )

    failures = []
    experiment_rows = []
    summary_rows = []

    previous_ids = {
        "A": set(),
        "B": set(),
    }

    # ---------------------------------------------------------
    # Build exact manifests
    # ---------------------------------------------------------

    for branch in BRANCHES:

        spec_b = (
            spectrum[
                spectrum["branch"]
                == branch
            ]
            .copy()
        )

        modal_b = (
            modal[
                modal["branch"]
                == branch
            ]
            .copy()
        )

        order_b = (
            order[
                order["branch"]
                == branch
            ]
            .copy()
            .sort_values(
                "anchor_order"
            )
        )

        if len(order_b) < max(
            BUDGETS
        ):
            raise RuntimeError(
                f"{branch}: only "
                f"{len(order_b)} ordered anchors."
            )

        for budget in BUDGETS:

            selected = (
                order_b[
                    order_b[
                        "anchor_order"
                    ]
                    <= budget
                ]
                .copy()
            )

            ids = set(
                selected[
                    "global_index"
                ].astype(int)
            )

            if len(ids) != budget:

                failures.append(
                    f"{branch}/N{budget}: "
                    f"{len(ids)} unique IDs"
                )

            if not previous_ids[
                branch
            ].issubset(ids):

                failures.append(
                    f"{branch}/N{budget}: "
                    "nestedness failure"
                )

            previous_ids[
                branch
            ] = ids

            # ---------------------------------------------
            # Join exact frozen C11 spectral data
            # ---------------------------------------------

            anchor = selected.merge(
                spec_b[
                    [
                        "global_index",
                        "Mach",
                        "alpha",
                        "cr_final",
                        "ci_final",
                    ]
                ],
                on="global_index",
                how="left",
                validate="one_to_one",
                suffixes=(
                    "_order",
                    "_ref",
                ),
            )

            if anchor[
                "cr_final"
            ].isna().any():

                raise RuntimeError(
                    f"{branch}/N{budget}: "
                    "missing spectral reference."
                )

            check_coordinate_match(
                anchor
            )

            # Verify C12b spectral values against frozen C11.
            if "cr_ref" in anchor.columns:

                dcr = np.max(
                    np.abs(
                        anchor[
                            "cr_ref"
                        ].to_numpy(float)
                        -
                        anchor[
                            "cr_final"
                        ].to_numpy(float)
                    )
                )

                dci = np.max(
                    np.abs(
                        anchor[
                            "ci_ref"
                        ].to_numpy(float)
                        -
                        anchor[
                            "ci_final"
                        ].to_numpy(float)
                    )
                )

                if max(
                    dcr,
                    dci,
                ) > 1e-13:

                    raise RuntimeError(
                        f"{branch}/N{budget}: "
                        "C12b/C11 spectral mismatch."
                    )

            # ---------------------------------------------
            # Join exact modal location
            # ---------------------------------------------

            anchor = anchor.merge(
                modal_b[
                    [
                        "global_index",
                        "slice_file",
                        "row_in_slice",
                        "source",
                    ]
                ],
                on="global_index",
                how="left",
                validate="one_to_one",
            )

            if anchor[
                "slice_file"
            ].isna().any():

                raise RuntimeError(
                    f"{branch}/N{budget}: "
                    "missing modal reference."
                )

            # ---------------------------------------------
            # Final anchor manifest
            # ---------------------------------------------

            final = pd.DataFrame(
                {
                    "anchor_order":
                        anchor[
                            "anchor_order"
                        ].astype(int),

                    "global_index":
                        anchor[
                            "global_index"
                        ].astype(int),

                    "branch":
                        branch,

                    "Mach":
                        anchor[
                            "Mach_ref"
                        ].astype(float),

                    "alpha":
                        anchor[
                            "alpha_ref"
                        ].astype(float),

                    "cr_ref":
                        anchor[
                            "cr_final"
                        ].astype(float),

                    "ci_ref":
                        anchor[
                            "ci_final"
                        ].astype(float),

                    "modal_slice_file":
                        anchor[
                            "slice_file"
                        ].astype(str),

                    "modal_row_in_slice":
                        anchor[
                            "row_in_slice"
                        ].astype(int),

                    "modal_source":
                        anchor[
                            "source"
                        ].astype(str),

                    "selection_reason":
                        anchor[
                            "selection_reason"
                        ].astype(str),

                    "diagnostic_complexity_score":
                        anchor[
                            "diagnostic_complexity_score"
                        ].astype(float),

                    "near_sonic":
                        anchor[
                            "near_sonic"
                        ],

                    "low_alpha":
                        anchor[
                            "low_alpha"
                        ],

                    "support_boundary":
                        anchor[
                            "support_boundary"
                        ],
                }
            )

            final = final.sort_values(
                "anchor_order"
            )

            anchor_name = (
                f"C12D_ANCHORS_"
                f"{branch}_N{budget:03d}.csv"
            )

            anchor_path = (
                OUTDIR
                / anchor_name
            )

            final.to_csv(
                anchor_path,
                index=False,
            )

            # ---------------------------------------------
            # Exact evaluation complement
            # ---------------------------------------------

            eval_df = (
                spec_b[
                    ~spec_b[
                        "global_index"
                    ].astype(int).isin(
                        ids
                    )
                ]
                .copy()
            )

            eval_modal = (
                modal_b[
                    [
                        "global_index",
                        "slice_file",
                        "row_in_slice",
                        "source",
                    ]
                ]
                .copy()
                .rename(
                    columns={
                        "source":
                            "modal_source"
                    }
                )
            )

            eval_df = eval_df.merge(
                eval_modal,
                on="global_index",
                how="left",
                validate="one_to_one",
            )

            eval_final = pd.DataFrame(
                {
                    "global_index":
                        eval_df[
                            "global_index"
                        ].astype(int),

                    "branch":
                        branch,

                    "Mach":
                        eval_df[
                            "Mach"
                        ].astype(float),

                    "alpha":
                        eval_df[
                            "alpha"
                        ].astype(float),

                    "cr_ref":
                        eval_df[
                            "cr_final"
                        ].astype(float),

                    "ci_ref":
                        eval_df[
                            "ci_final"
                        ].astype(float),

                    "modal_slice_file":
                        eval_df[
                            "slice_file"
                        ].astype(str),

                    "modal_row_in_slice":
                        eval_df[
                            "row_in_slice"
                        ].astype(int),

                    "modal_source":
                        eval_df[
                            "modal_source"
                        ].astype(str),
                }
            )

            eval_final = (
                eval_final
                .sort_values(
                    [
                        "Mach",
                        "alpha",
                        "global_index",
                    ]
                )
            )

            eval_name = (
                f"C12D_EVAL_"
                f"{branch}_N{budget:03d}.csv"
            )

            eval_path = (
                OUTDIR
                / eval_name
            )

            eval_final.to_csv(
                eval_path,
                index=False,
            )

            if (
                len(final)
                + len(eval_final)
                != len(spec_b)
            ):

                failures.append(
                    f"{branch}/N{budget}: "
                    "train/eval partition mismatch"
                )

            if set(
                final[
                    "global_index"
                ].astype(int)
            ).intersection(
                set(
                    eval_final[
                        "global_index"
                    ].astype(int)
                )
            ):

                failures.append(
                    f"{branch}/N{budget}: "
                    "anchor/eval leakage"
                )

            experiment_rows.append(
                {
                    "experiment_id":
                        (
                            f"{branch}_N"
                            f"{budget:03d}"
                        ),

                    "branch":
                        branch,

                    "anchor_budget":
                        budget,

                    "anchor_manifest":
                        str(
                            anchor_path.relative_to(
                                ROOT
                            )
                        ),

                    "evaluation_manifest":
                        str(
                            eval_path.relative_to(
                                ROOT
                            )
                        ),

                    "n_anchor":
                        len(final),

                    "n_eval":
                        len(eval_final),

                    "screening_seed":
                        SCREENING_SEED,

                    "status":
                        "READY",
                }
            )

            summary_rows.append(
                {
                    "branch":
                        branch,

                    "budget":
                        budget,

                    "n_anchor":
                        len(final),

                    "n_eval":
                        len(eval_final),

                    "n_subsonic_anchor":
                        int(
                            (
                                final["Mach"]
                                < 1.0
                            ).sum()
                        ),

                    "n_sonic_anchor":
                        int(
                            np.isclose(
                                final["Mach"],
                                1.0,
                                atol=1e-12,
                                rtol=0.0,
                            ).sum()
                        ),

                    "n_supersonic_anchor":
                        int(
                            (
                                final["Mach"]
                                > 1.0
                            ).sum()
                        ),

                    "n_low_alpha_anchor":
                        int(
                            pd.Series(
                                final[
                                    "low_alpha"
                                ]
                            )
                            .astype(str)
                            .str.lower()
                            .isin(
                                [
                                    "true",
                                    "1",
                                ]
                            )
                            .sum()
                        ),
                }
            )

    experiments = pd.DataFrame(
        experiment_rows
    )

    summary = pd.DataFrame(
        summary_rows
    )

    experiments.to_csv(
        OUTDIR
        / "C12D_EXPERIMENTS.csv",
        index=False,
    )

    summary.to_csv(
        REPORTDIR
        / "C12D_MANIFEST_SUMMARY.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Freeze protocol
    # ---------------------------------------------------------

    protocol = {
        "stage":
            "C12d_anchor_ablation_protocol",

        "purpose":
            (
                "determine the minimum number of "
                "joint spectral+modal anchors required "
                "for a global physics-informed model "
                "on each physical branch"
            ),

        "reference":
            {
                "spectral":
                    (
                        "classical_ref/spectral/C11/"
                        "reference_jet_all_full.csv"
                    ),

                "modal_index":
                    (
                        "classical_ref/modal/C11/"
                        "C11_MODAL_INDEX.csv"
                    ),

                "status":
                    "C11 CLOSED / PASS",
            },

        "branches":
            [
                "A",
                "B",
            ],

        "model_strategy":
            (
                "one global PINN per physical branch; "
                "no domain decomposition in the "
                "baseline ablation"
            ),

        "anchor_definition":
            (
                "one (Mach, alpha) location jointly "
                "supervising cr_ref, ci_ref and the "
                "full canonical pressure mode p_ref(y)"
            ),

        "budgets":
            BUDGETS,

        "nested_anchor_sets":
            True,

        "screening":
            {
                "seed":
                    SCREENING_SEED,

                "purpose":
                    (
                        "first-pass comparison of all "
                        "anchor budgets under identical "
                        "training settings"
                    ),
            },

        "confirmation":
            {
                "seeds":
                    CONFIRMATION_SEEDS,

                "purpose":
                    (
                        "repeat only the smallest passing "
                        "budget and adjacent budgets after "
                        "screening"
                    ),
            },

        "fixed_across_budget_ablation":
            [
                "network architecture",
                "physics collocation strategy",
                "number of physics points",
                "boundary-condition sampling",
                "optimizer",
                "learning-rate schedule",
                "number of optimization steps",
                "loss definitions",
                "loss weights",
                "initialization seed during screening",
                "evaluation reference",
            ],

        "evaluation":
            {
                "primary_set":
                    (
                        "all C11 points of the branch "
                        "that are not anchors for that run"
                    ),

                "spectral_metrics":
                    [
                        "cr MAE",
                        "cr max absolute error",
                        "ci MAE",
                        "ci max absolute error",
                    ],

                "modal_metrics":
                    [
                        "phase-invariant pressure relL2",
                        "normalized pressure overlap",
                        "mean",
                        "p95",
                        "max/min as applicable",
                    ],

                "regional_audits":
                    [
                        "low alpha",
                        "near sonic Mach=1",
                        "supersonic",
                        "support boundary",
                        "high-complexity regions",
                    ],
            },

        "selection_rule":
            (
                "select the smallest anchor budget "
                "that satisfies the final spectral and "
                "modal accuracy criteria; do not select "
                "the budget solely from the C12c IDW proxy"
            ),

        "domain_decomposition_policy":
            (
                "only test MoE/XPINN/domain decomposition "
                "after the global-PINN baseline, and compare "
                "at equal total classical-anchor budget"
            ),
    }

    (
        OUTDIR
        / "C12D_PROTOCOL.json"
    ).write_text(
        json.dumps(
            protocol,
            indent=2,
        )
        + "\n"
    )

    # ---------------------------------------------------------
    # Freeze upstream hashes
    # ---------------------------------------------------------

    provenance = {
        "C12B_ANCHOR_ORDER_SHA256":
            sha256(
                ORDER_FILE
            ),

        "C11_SPECTRUM_SHA256":
            sha256(
                SPECTRUM_FILE
            ),

        "C11_MODAL_INDEX_SHA256":
            sha256(
                MODAL_INDEX_FILE
            ),
    }

    (
        OUTDIR
        / "C12D_PROVENANCE.json"
    ).write_text(
        json.dumps(
            provenance,
            indent=2,
        )
        + "\n"
    )

    # ---------------------------------------------------------
    # Status
    # ---------------------------------------------------------

    status = {
        "stage":
            "C12d_anchor_ablation_protocol",

        "status":
            (
                "PASS"
                if not failures
                else "FAIL"
            ),

        "n_experiments":
            len(experiments),

        "branches":
            BRANCHES,

        "budgets":
            BUDGETS,

        "screening_seed":
            SCREENING_SEED,

        "confirmation_seeds":
            CONFIRMATION_SEEDS,

        "nested_sets_verified":
            not any(
                "nestedness"
                in x
                for x in failures
            ),

        "anchor_eval_leakage":
            any(
                "leakage"
                in x
                for x in failures
            ),

        "failures":
            failures,
    }

    (
        OUTDIR
        / "C12D_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    # ---------------------------------------------------------
    # Checksums for generated C12d assets
    # ---------------------------------------------------------

    checksum_file = (
        OUTDIR
        / "SHA256SUMS.txt"
    )

    files = sorted(
        p
        for p in OUTDIR.iterdir()
        if (
            p.is_file()
            and
            p != checksum_file
        )
    )

    with checksum_file.open(
        "w"
    ) as f:

        for path in files:

            f.write(
                f"{sha256(path)}  "
                f"{path.name}\n"
            )

    print(
        "=" * 110
    )

    print(
        "C12d — FROZEN ANCHOR "
        "ABLATION PROTOCOL"
    )

    print(
        "=" * 110
    )

    print()

    print(
        summary.to_string(
            index=False
        )
    )

    print()

    print(
        experiments.to_string(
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

    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
