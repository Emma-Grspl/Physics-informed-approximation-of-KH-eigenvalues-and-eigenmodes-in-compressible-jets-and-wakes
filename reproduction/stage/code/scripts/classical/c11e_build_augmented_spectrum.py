#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

C10 = (
    ROOT
    / "classical_ref/spectral/C10/"
    / "reference_jet_all_full.csv"
)

RECOVERY = (
    ROOT
    / "results/classical/global_v1/"
    / "central_atlas_recovery/analysis/"
    / "C11D_RECOVERY_AUDIT_FULL.csv"
)

OUTDIR = (
    ROOT
    / "results/classical/global_v1/"
    / "augmented_reference"
)


def as_bool(s):
    return (
        s.astype(str)
        .str.lower()
        .eq("true")
    )


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    base = pd.read_csv(C10)
    rec = pd.read_csv(RECOVERY)

    if len(base) != 8750:
        raise RuntimeError(
            f"Expected 8750 C10 rows, got {len(base)}."
        )

    if len(rec) != 462:
        raise RuntimeError(
            f"Expected 462 recovered rows, got {len(rec)}."
        )

    certified = as_bool(
        rec["certified_bool"]
        if "certified_bool" in rec.columns
        else rec["certified"]
    )

    if not certified.all():
        raise RuntimeError(
            "Not all 462 recovered roots are certified."
        )

    # Existing coordinate set.
    old_keys = set(
        zip(
            base["branch"].astype(str),
            base["Mach"].round(10),
            base["alpha"].round(10),
        )
    )

    rec_keys = [
        (
            str(b),
            round(float(M), 10),
            round(float(a), 10),
        )
        for b, M, a in zip(
            rec["branch"],
            rec["Mach"],
            rec["alpha"],
        )
    ]

    if len(set(rec_keys)) != 462:
        raise RuntimeError(
            "Duplicate coordinates in recovered set."
        )

    overlap = [
        key
        for key in rec_keys
        if key in old_keys
    ]

    if overlap:
        raise RuntimeError(
            f"{len(overlap)} recovered coordinates "
            "already exist in C10."
        )

    # Build rows with exactly the same schema as C10.
    new_rows = []

    next_global_index = (
        int(
            base["global_index"].max()
        )
        + 1
    )

    for j, row in rec.reset_index(
        drop=True
    ).iterrows():

        out = {
            col: np.nan
            for col in base.columns
        }

        branch = str(
            row["branch"]
        )

        Mach = float(
            row["Mach"]
        )

        if abs(Mach) < 1e-14:
            Mach = 0.0

        alpha = float(
            row["alpha"]
        )

        cr = float(
            row["cr_seed"]
        )

        ci = float(
            row["ci_seed"]
        )

        validation_residual = max(
            float(
                row[
                    "residual_L15_y05"
                ]
            ),
            float(
                row[
                    "residual_L40_y05"
                ]
            ),
        )

        values = {
            "global_index":
                next_global_index + j,

            "branch":
                branch,

            "Mach":
                Mach,

            "alpha":
                alpha,

            "cr_final":
                cr,

            "ci_final":
                ci,

            "omega_i_final":
                alpha * ci,

            "C10_validation_class":
                "C11d_C1_recovered",

            "C10_threshold_pass":
                True,

            "C10_validation_residual":
                validation_residual,

            "continuity_delta":
                np.nan,

            "delta_cr_from_C9":
                np.nan,

            "delta_ci_from_C9":
                np.nan,

            "delta_c_from_C9":
                np.nan,

            "preferred_parity":
                str(
                    row[
                        "preferred_parity"
                    ]
                ),

            "expected_parity":
                (
                    "odd"
                    if branch == "A"
                    else "even"
                ),

            "parity_separation_ratio":
                float(
                    row[
                        "parity_separation_ratio"
                    ]
                ),

            "gamma_mismatch":
                float(
                    row[
                        "modal_matching_y1"
                    ]
                ),

            "certification_residual":
                validation_residual,

            "source_family":
                "C1_central_atlas_recovered",

            "source_priority":
                250,

            "source_path":
                (
                    "archive/legacy_20261002/"
                    "subsonic/assets/classical/"
                    "jet_atlas/coarse/"
                    "table_jet_atlas_coarse_full_all.csv"
                ),

            "source":
                "C11d_recovery",
        }

        for col, value in values.items():

            if col in out:
                out[col] = value

        new_rows.append(out)

    new = pd.DataFrame(
        new_rows,
        columns=base.columns,
    )

    full = pd.concat(
        [
            base,
            new,
        ],
        ignore_index=True,
    )

    if len(full) != 9212:
        raise RuntimeError(
            f"Expected 9212 rows, got {len(full)}."
        )

    if full["global_index"].duplicated().any():
        raise RuntimeError(
            "Duplicate global_index."
        )

    if full.duplicated(
        subset=[
            "branch",
            "Mach",
            "alpha",
        ]
    ).any():
        raise RuntimeError(
            "Duplicate spectral coordinates."
        )

    if not np.isfinite(
        full[
            [
                "cr_final",
                "ci_final",
            ]
        ].to_numpy(
            dtype=float
        )
    ).all():

        raise RuntimeError(
            "Non-finite final eigenvalues."
        )

    if not (
        full["ci_final"] > 0.0
    ).all():

        raise RuntimeError(
            "Non-positive ci."
        )

    full = full.sort_values(
        [
            "branch",
            "Mach",
            "alpha",
        ]
    ).reset_index(
        drop=True
    )

    full.to_csv(
        OUTDIR
        / "C11E_spectrum_all.csv",
        index=False,
    )

    for branch in ["A", "B"]:

        full[
            full["branch"] == branch
        ].to_csv(
            OUTDIR
            / f"C11E_spectrum_branch{branch}.csv",
            index=False,
        )

    recovered = full[
        full[
            "C10_validation_class"
        ]
        == "C11d_C1_recovered"
    ].copy()

    status = {
        "stage":
            "C11e_augmented_spectrum",

        "status":
            "PASS",

        "n_original_C10":
            8750,

        "n_recovered":
            int(
                len(recovered)
            ),

        "n_total":
            int(
                len(full)
            ),

        "branch_A":
            int(
                (
                    full["branch"] == "A"
                ).sum()
            ),

        "branch_B":
            int(
                (
                    full["branch"] == "B"
                ).sum()
            ),

        "recovered_A":
            int(
                (
                    recovered["branch"] == "A"
                ).sum()
            ),

        "recovered_B":
            int(
                (
                    recovered["branch"] == "B"
                ).sum()
            ),
    }

    (
        OUTDIR
        / "C11E_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print(
        json.dumps(
            status,
            indent=2,
        )
    )

    print()
    print(
        recovered[
            [
                "global_index",
                "branch",
                "Mach",
                "alpha",
                "cr_final",
                "ci_final",
                "C10_validation_residual",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
