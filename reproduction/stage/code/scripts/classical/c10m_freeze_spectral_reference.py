#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import shutil

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SRC = (
    ROOT
    / "results/classical/global_v1/"
    / "spectral_final"
)

ANALYSIS = (
    SRC
    / "analysis"
)

NUMERICS = (
    ROOT
    / "assets/manifests/"
    / "classical_global_v1/"
    / "C10_FROZEN_NUMERICS.json"
)

DEST = (
    ROOT
    / "classical_ref/spectral/C10"
)


def sha256(
    path: Path,
):

    h = hashlib.sha256()

    with path.open(
        "rb"
    ) as f:

        for block in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):

            h.update(
                block
            )

    return h.hexdigest()


def main():

    audit = json.loads(
        (
            ANALYSIS
            / "C10L_STATUS.json"
        ).read_text()
    )

    if audit[
        "status"
    ] != "PASS":

        raise RuntimeError(
            "C10l did not PASS. "
            "Reference will not be frozen."
        )

    if DEST.exists():

        existing = list(
            DEST.iterdir()
        )

        if existing:

            raise RuntimeError(
                f"{DEST} already exists and "
                "is non-empty. Refusing to "
                "overwrite a frozen reference."
            )

    DEST.mkdir(
        parents=True,
        exist_ok=True,
    )

    copies = {
        SRC
        / "C10_spectrum_all.csv":
            DEST
            / "reference_jet_all_full.csv",

        SRC
        / "C10_spectrum_branchA.csv":
            DEST
            / "reference_jet_branchA_full.csv",

        SRC
        / "C10_spectrum_branchB.csv":
            DEST
            / "reference_jet_branchB_full.csv",

        SRC
        / "C10K_STATUS.json":
            DEST
            / "C10K_ASSEMBLY_STATUS.json",

        ANALYSIS
        / "C10L_STATUS.json":
            DEST
            / "C10L_AUDIT_STATUS.json",

        ANALYSIS
        / "C10L_SUMMARY.csv":
            DEST
            / "C10L_AUDIT_SUMMARY.csv",

        ANALYSIS
        / "C10L_SONIC_AUDIT.csv":
            DEST
            / "C10L_SONIC_AUDIT.csv",
    }

    for src, dst in (
        copies.items()
    ):

        if not src.exists():

            raise FileNotFoundError(
                src
            )

        shutil.copy2(
            src,
            dst,
        )

    if NUMERICS.exists():

        shutil.copy2(
            NUMERICS,
            DEST
            / "C10_FROZEN_NUMERICS.json",
        )

    table = pd.read_csv(
        DEST
        / "reference_jet_all_full.csv"
    )

    counts = (
        table[
            "C10_validation_class"
        ]
        .value_counts()
        .to_dict()
    )

    status = {
        "stage":
            "C10",

        "status":
            "CLOSED / PASS",

        "description":
            (
                "Frozen final classical "
                "Bickley-jet spectral "
                "reference for Part III."
            ),

        "n_total":
            int(
                len(
                    table
                )
            ),

        "branch_A":
            {
                "n_points":
                    int(
                        (
                            table[
                                "branch"
                            ]
                            == "A"
                        ).sum()
                    ),

                "Mach_min":
                    float(
                        table[
                            table[
                                "branch"
                            ]
                            == "A"
                        ][
                            "Mach"
                        ].min()
                    ),

                "Mach_max":
                    float(
                        table[
                            table[
                                "branch"
                            ]
                            == "A"
                        ][
                            "Mach"
                        ].max()
                    ),
            },

        "branch_B":
            {
                "n_points":
                    int(
                        (
                            table[
                                "branch"
                            ]
                            == "B"
                        ).sum()
                    ),

                "Mach_min":
                    float(
                        table[
                            table[
                                "branch"
                            ]
                            == "B"
                        ][
                            "Mach"
                        ].min()
                    ),

                "Mach_max_resolved":
                    float(
                        table[
                            table[
                                "branch"
                            ]
                            == "B"
                        ][
                            "Mach"
                        ].max()
                    ),
            },

        "validation_classes":
            {
                str(k):
                    int(v)
                for k, v in (
                    counts.items()
                )
            },

        "n_universal_residual_pass":
            int(
                table[
                    "C10_threshold_pass"
                ]
                .astype(str)
                .str.lower()
                .eq("true")
                .sum()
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
                table[
                    "delta_c_from_C9"
                ].max()
            ),

        "provenance":
            (
                "C9 immutable reference "
                "+ C10e global audit "
                "+ C10f local refinement "
                "+ C10g alternate matching "
                "+ C10j/C10j2 continuity "
                "+ C10l global audit"
            ),

        "scope_note":
            (
                "This directory freezes the "
                "spectral reference only. "
                "The global modal pressure "
                "reference is produced separately."
            ),
    }

    (
        DEST
        / "C10_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    readme = """# C10 — Final classical spectral reference

Status: CLOSED / PASS.

This directory contains the frozen final Bickley-jet spectral
reference used by the Part-III PINN study.

## Contents

- reference_jet_all_full.csv
- reference_jet_branchA_full.csv
- reference_jet_branchB_full.csv
- C10_STATUS.json
- C10K_ASSEMBLY_STATUS.json
- C10L_AUDIT_STATUS.json
- C10L_AUDIT_SUMMARY.csv
- C10L_SONIC_AUDIT.csv
- C10_FROZEN_NUMERICS.json
- SHA256SUMS.txt

## Validation

The reference contains 8750 unstable eigenvalues:

- branch A: 3578
- branch B: 5172

Validation classes:

- 7189 C9_direct
- 1431 C10f_primary
- 128 C10g_alt_matching
- 2 C10f_continuity_conditioned

Thus 8748 / 8750 points satisfy the universal residual
certification threshold.

The two conditioned points are global indices 5000 and 8563.
They retain the C10f eigenvalues and are explicitly documented as
continuity-conditioned rather than universal residual passes.

Their acceptance is based on branch identity, correct even-pressure
parity, local spectral continuity and the dedicated C10j/C10j2 audits.

## Immutability

C9 remains unchanged.

C10 is the frozen spectral input for construction of the global
pressure-mode reference, training assets and PINN benchmarks.

Do not modify these files in place. Any later correction must create
a new reference version.
"""

    (
        DEST
        / "README.md"
    ).write_text(
        readme
    )

    manifest = pd.DataFrame(
        [
            {
                "component":
                    "base_reference",

                "source":
                    "classical_ref/spectral/C9",

                "role":
                    "immutable C9 spectral input",
            },
            {
                "component":
                    "global_audit",

                "source":
                    (
                        "results/classical/global_v1/"
                        "spectral_audit"
                    ),

                "role":
                    "C10e audit",
            },
            {
                "component":
                    "refinement",

                "source":
                    (
                        "results/classical/global_v1/"
                        "spectral_refinement"
                    ),

                "role":
                    "C10f corrected roots",
            },
            {
                "component":
                    "conditioning",

                "source":
                    (
                        "results/classical/global_v1/"
                        "spectral_conditioning"
                    ),

                "role":
                    "C10g alternate matching audit",
            },
            {
                "component":
                    "final_two",

                "source":
                    (
                        "results/classical/global_v1/"
                        "final_two_audit"
                    ),

                "role":
                    "C10j/C10j2 continuity decision",
            },
            {
                "component":
                    "final_audit",

                "source":
                    (
                        "results/classical/global_v1/"
                        "spectral_final/analysis"
                    ),

                "role":
                    "C10l final audit",
            },
        ]
    )

    manifest.to_csv(
        DEST
        / "source_manifest.csv",
        index=False,
    )

    files = sorted(
        p
        for p in DEST.iterdir()
        if (
            p.is_file()
            and p.name
            != "SHA256SUMS.txt"
        )
    )

    lines = []

    for path in files:

        lines.append(
            f"{sha256(path)}  "
            f"{path.name}"
        )

    (
        DEST
        / "SHA256SUMS.txt"
    ).write_text(
        "\n".join(
            lines
        )
        + "\n"
    )

    print(
        "=" * 100
    )

    print(
        "C10 SPECTRAL REFERENCE FROZEN"
    )

    print(
        "=" * 100
    )

    print(
        json.dumps(
            status,
            indent=2,
        )
    )

    print()
    print(
        "Directory:",
        DEST,
    )


if __name__ == "__main__":
    main()
