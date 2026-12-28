#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SPECTRAL_SRC = (
    ROOT
    / "results/classical/global_v1/"
    / "augmented_reference"
)

MODAL_OLD_DIR = (
    ROOT
    / "results/classical/global_v1/"
    / "modal_production/slices"
)

MODAL_NEW_DIR = (
    ROOT
    / "results/classical/global_v1/"
    / "modal_recovery/slices"
)

OLD_MANIFEST = (
    ROOT
    / "assets/manifests/classical_global_v1/"
    / "C11_MODAL_SLICE_MANIFEST.csv"
)

NEW_MANIFEST = (
    ROOT
    / "assets/manifests/classical_global_v1/"
    / "C11F_RECOVERED_MODAL_SLICE_MANIFEST.csv"
)

AUDIT_DIR = (
    ROOT
    / "results/classical/global_v1/"
    / "modal_augmented/analysis"
)

SPECTRAL_DST = (
    ROOT
    / "classical_ref/spectral/C11"
)

MODAL_DST = (
    ROOT
    / "classical_ref/modal/C11"
)

SLICE_DST = (
    MODAL_DST
    / "slices"
)

AUDIT_DST = (
    MODAL_DST
    / "audit"
)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def copy_file(src, dst):

    if not src.exists():
        raise FileNotFoundError(src)

    dst.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        src,
        dst,
    )


def main():

    # ---------------------------------------------------------
    # Validate upstream PASS
    # ---------------------------------------------------------

    status_path = (
        AUDIT_DIR
        / "C11G_STATUS.json"
    )

    status = json.loads(
        status_path.read_text()
    )

    if status["status"] != "PASS":
        raise RuntimeError(
            "C11G is not PASS."
        )

    if status["n_spectral_points"] != 9212:
        raise RuntimeError(
            "Unexpected spectral count."
        )

    if status["n_modes_loaded"] != 9212:
        raise RuntimeError(
            "Unexpected modal count."
        )

    if status["hard_failures"]:
        raise RuntimeError(
            "C11G contains hard failures."
        )

    # ---------------------------------------------------------
    # Create destination
    # ---------------------------------------------------------

    SPECTRAL_DST.mkdir(
        parents=True,
        exist_ok=True,
    )

    SLICE_DST.mkdir(
        parents=True,
        exist_ok=True,
    )

    AUDIT_DST.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------
    # Spectral reference
    # ---------------------------------------------------------

    spectral_map = {
        "C11E_spectrum_all.csv":
            "reference_jet_all_full.csv",

        "C11E_spectrum_branchA.csv":
            "reference_jet_branchA_full.csv",

        "C11E_spectrum_branchB.csv":
            "reference_jet_branchB_full.csv",
    }

    for src_name, dst_name in spectral_map.items():

        copy_file(
            SPECTRAL_SRC / src_name,
            SPECTRAL_DST / dst_name,
        )

    spectrum = pd.read_csv(
        SPECTRAL_DST
        / "reference_jet_all_full.csv"
    )

    if len(spectrum) != 9212:
        raise RuntimeError(
            f"Expected 9212 rows, got {len(spectrum)}."
        )

    counts = (
        spectrum["branch"]
        .value_counts()
        .to_dict()
    )

    if counts != {
        "B": 5403,
        "A": 3809,
    }:
        raise RuntimeError(
            f"Unexpected branch counts: {counts}"
        )

    # ---------------------------------------------------------
    # Modal slices
    # ---------------------------------------------------------

    old = pd.read_csv(
        OLD_MANIFEST
    )

    new = pd.read_csv(
        NEW_MANIFEST
    )

    old = old.copy()
    new = new.copy()

    old["freeze_source"] = (
        "C11a_original"
    )

    new["freeze_source"] = (
        "C11f_recovered"
    )

    slice_records = []
    index_records = []

    for manifest, src_dir, source in [
        (
            old,
            MODAL_OLD_DIR,
            "C11a_original",
        ),
        (
            new,
            MODAL_NEW_DIR,
            "C11f_recovered",
        ),
    ]:

        for _, row in manifest.iterrows():

            filename = str(
                row["slice_file"]
            )

            src = (
                src_dir
                / filename
            )

            dst = (
                SLICE_DST
                / filename
            )

            copy_file(
                src,
                dst,
            )

            with np.load(
                dst,
                allow_pickle=False,
            ) as z:

                gids = np.atleast_1d(
                    np.asarray(
                        z["global_index"],
                        dtype=int,
                    )
                ).reshape(-1)

                alpha = np.atleast_1d(
                    np.asarray(
                        z["alpha"],
                        dtype=float,
                    )
                ).reshape(-1)

                if alpha.size == 1:
                    alpha = np.full(
                        len(gids),
                        float(alpha[0]),
                    )

                branch_raw = np.asarray(
                    z["branch"]
                )

                if branch_raw.ndim == 0:
                    branch_values = [
                        str(
                            branch_raw.item().decode()
                            if isinstance(
                                branch_raw.item(),
                                bytes,
                            )
                            else branch_raw.item()
                        )
                    ] * len(gids)

                else:
                    branch_values = []

                    for x in branch_raw.reshape(-1):

                        if isinstance(x, bytes):
                            x = x.decode()

                        branch_values.append(
                            str(x)
                        )

                    if len(branch_values) == 1:
                        branch_values *= len(gids)

                Mach_raw = np.asarray(
                    z["Mach"],
                    dtype=float,
                )

                if Mach_raw.ndim == 0:
                    Mach_values = np.full(
                        len(gids),
                        float(Mach_raw),
                    )

                else:
                    Mach_values = (
                        Mach_raw.reshape(-1)
                    )

                    if len(Mach_values) == 1:
                        Mach_values = np.full(
                            len(gids),
                            float(
                                Mach_values[0]
                            ),
                        )

            slice_records.append(
                {
                    "slice_file":
                        filename,

                    "source":
                        source,

                    "n_modes":
                        int(
                            len(gids)
                        ),

                    "sha256":
                        sha256(dst),
                }
            )

            for k, gid in enumerate(gids):

                index_records.append(
                    {
                        "global_index":
                            int(gid),

                        "branch":
                            branch_values[k],

                        "Mach":
                            float(
                                Mach_values[k]
                            ),

                        "alpha":
                            float(
                                alpha[k]
                            ),

                        "slice_file":
                            filename,

                        "row_in_slice":
                            int(k),

                        "source":
                            source,
                    }
                )

    slice_manifest = pd.DataFrame(
        slice_records
    )

    modal_index = pd.DataFrame(
        index_records
    )

    if len(modal_index) != 9212:
        raise RuntimeError(
            f"Modal index has "
            f"{len(modal_index)} rows."
        )

    if modal_index[
        "global_index"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate modal global_index."
        )

    if set(
        modal_index[
            "global_index"
        ]
    ) != set(
        spectrum[
            "global_index"
        ]
    ):
        raise RuntimeError(
            "Spectral/modal global_index mismatch."
        )

    slice_manifest.to_csv(
        MODAL_DST
        / "C11_MODAL_SLICE_MANIFEST.csv",
        index=False,
    )

    modal_index.sort_values(
        "global_index"
    ).to_csv(
        MODAL_DST
        / "C11_MODAL_INDEX.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Freeze important audits
    # ---------------------------------------------------------

    audit_files = [
        "C11G_STATUS.json",
        "C11G_CONTINUITY_SUMMARY.csv",
        "C11G_MODE_DIAGNOSTICS.csv",
        "C11G_LOCAL_CONTINUITY_PAIRS.csv",
        "C11G_RECOVERED_CONTINUITY_PAIRS.csv",
        "C11G_SONIC_CONTINUITY.csv",
        "C11G_WARNING_PAIRS.csv",
        "C11G_REVIEW_PAIRS.csv",
        "C11G_NONLOCAL_ALPHA_GAPS.csv",
    ]

    for name in audit_files:

        copy_file(
            AUDIT_DIR / name,
            AUDIT_DST / name,
        )

    # ---------------------------------------------------------
    # Numerics
    # ---------------------------------------------------------

    numerics = {
        "pressure_domain": [
            -15.0,
            15.0,
        ],

        "n_y": 751,

        "output_dy": 0.04,

        "extent": 15.0,

        "matching_y": 1.0,

        "max_step": 0.4,

        "rtol": 1e-12,

        "atol": 1e-14,

        "method": "DOP853",

        "canonical_pressure_parity": {
            "A": "odd",
            "B": "even",
        },

        "phase_convention":
            "p(y=1) real positive",

        "amplitude_convention":
            "max_y |p(y)| = 1",
    }

    (
        MODAL_DST
        / "C11_FROZEN_NUMERICS.json"
    ).write_text(
        json.dumps(
            numerics,
            indent=2,
        )
        + "\n"
    )

    # ---------------------------------------------------------
    # Status
    # ---------------------------------------------------------

    final_status = {
        "stage":
            "C11_global_spectral_modal_reference",

        "status":
            "CLOSED",

        "audit_status":
            "PASS",

        "parent_spectral_reference":
            "C10",

        "augmentation":
            "C11d recovered C1 central atlas",

        "n_spectral_points":
            9212,

        "branch_A":
            3809,

        "branch_B":
            5403,

        "n_modal_points":
            9212,

        "n_original_C11a":
            8750,

        "n_recovered_C11f":
            462,

        "n_modal_slices":
            int(
                len(slice_manifest)
            ),

        "min_global_local_overlap":
            float(
                status[
                    "min_global_local_overlap"
                ]
            ),

        "min_recovered_overlap":
            float(
                status[
                    "min_overlap_involving_recovered"
                ]
            ),

        "min_sonic_overlap":
            float(
                status[
                    "min_sonic_overlap"
                ]
            ),

        "n_overlap_below_0p95":
            int(
                status[
                    "n_overlap_below_0p95"
                ]
            ),

        "n_overlap_below_0p90":
            int(
                status[
                    "n_overlap_below_0p90"
                ]
            ),

        "n_nonlocal_alpha_gaps":
            int(
                status[
                    "n_nonlocal_alpha_gaps"
                ]
            ),

        "hard_failures":
            status[
                "hard_failures"
            ],
    }

    (
        MODAL_DST
        / "C11_STATUS.json"
    ).write_text(
        json.dumps(
            final_status,
            indent=2,
        )
        + "\n"
    )

    (
        SPECTRAL_DST
        / "C11_STATUS.json"
    ).write_text(
        json.dumps(
            final_status,
            indent=2,
        )
        + "\n"
    )

    # ---------------------------------------------------------
    # README
    # ---------------------------------------------------------

    readme = """# C11 frozen global classical reference

Status: CLOSED / PASS

C11 augments immutable C10 with the 462 certified
central-atlas roots recovered from the historical C1 atlas.

Spectrum:
- total: 9212
- branch A: 3809
- branch B: 5403

Pressure modes:
- total: 9212
- original C11a: 8750
- recovered C11f: 462
- y in [-15, 15]
- 751 points
- dy = 0.04
- branch A pressure parity: odd
- branch B pressure parity: even
- phase: p(y=1) real and positive
- normalization: max |p| = 1

C10 remains immutable and unchanged.
"""

    (
        MODAL_DST
        / "README.md"
    ).write_text(
        readme
    )

    (
        SPECTRAL_DST
        / "README.md"
    ).write_text(
        readme
    )

    # ---------------------------------------------------------
    # Global checksums
    # ---------------------------------------------------------

    for directory in [
        SPECTRAL_DST,
        MODAL_DST,
    ]:

        checksum_file = (
            directory
            / "SHA256SUMS.txt"
        )

        paths = sorted(
            p
            for p in directory.rglob("*")
            if (
                p.is_file()
                and
                p != checksum_file
            )
        )

        with checksum_file.open(
            "w"
        ) as f:

            for path in paths:

                rel = path.relative_to(
                    directory
                )

                f.write(
                    f"{sha256(path)}  {rel}\n"
                )

    print(
        json.dumps(
            final_status,
            indent=2,
        )
    )

    print()
    print(
        "C11 FREEZE: PASS"
    )


if __name__ == "__main__":
    main()
