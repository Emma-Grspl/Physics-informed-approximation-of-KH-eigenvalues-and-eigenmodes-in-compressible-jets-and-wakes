#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SLICE_DIR = (
    ROOT
    / "results/classical/global_v1/"
    / "modal_production/slices"
)

SLICE_MANIFEST = (
    ROOT
    / "assets/manifests/"
    / "classical_global_v1/"
    / "C11_MODAL_SLICE_MANIFEST.csv"
)

INDEX_FILE = (
    ROOT
    / "assets/manifests/"
    / "classical_global_v1/"
    / "C11_MODAL_PRODUCTION_INDEX.csv"
)

OUTDIR = (
    ROOT
    / "results/classical/global_v1/"
    / "modal_production/analysis"
)

N_TOTAL = 8750
N_Y = 751

GRID_TOL = 1e-10
PARITY_TOL = 1e-10
CENTER_TOL = 1e-10
NORMALIZATION_TOL = 1e-10
PHASE_TOL = 1e-10
SPECTRUM_TOL = 1e-13

CONTINUITY_WARN_OVERLAP = 0.95
CONTINUITY_REVIEW_OVERLAP = 0.90


def pressure_metrics(
    p1,
    p2,
):

    n1 = np.linalg.norm(
        p1
    )

    n2 = np.linalg.norm(
        p2
    )

    if (
        n1 <= 0.0
        or n2 <= 0.0
    ):

        return (
            np.nan,
            np.nan,
        )

    inner = np.vdot(
        p1,
        p2,
    )

    overlap = float(
        abs(
            inner
        )
        / (
            n1
            * n2
        )
    )

    overlap = min(
        max(
            overlap,
            0.0,
        ),
        1.0,
    )

    if abs(
        inner
    ) > 0.0:

        rotation = np.exp(
            -1j
            * np.angle(
                inner
            )
        )

    else:

        rotation = 1.0 + 0.0j

    aligned = (
        p2
        * rotation
    )

    rel_l2 = float(
        np.linalg.norm(
            aligned
            - p1
        )
        / n1
    )

    return (
        overlap,
        rel_l2,
    )


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = pd.read_csv(
        SLICE_MANIFEST
    )

    index = pd.read_csv(
        INDEX_FILE
    ).sort_values(
        "mode_row"
    )

    failures = []

    # ======================================================
    # File accounting
    # ======================================================

    expected_files = set(
        manifest[
            "slice_file"
        ].astype(
            str
        )
    )

    actual_files = set(
        p.name
        for p in (
            SLICE_DIR.glob(
                "mode_pressure_*.npz"
            )
        )
    )

    missing = sorted(
        expected_files
        - actual_files
    )

    extra = sorted(
        actual_files
        - expected_files
    )

    print(
        "=" * 110
    )

    print(
        "C11b — GLOBAL PRESSURE-MODE AUDIT"
    )

    print(
        "=" * 110
    )

    print(
        "expected slice files =",
        len(
            expected_files
        )
    )

    print(
        "actual slice files   =",
        len(
            actual_files
        )
    )

    print(
        "missing =",
        len(
            missing
        )
    )

    print(
        "extra   =",
        len(
            extra
        )
    )

    if missing:

        failures.append(
            f"{len(missing)} missing slice files."
        )

    if extra:

        failures.append(
            f"{len(extra)} unexpected slice files."
        )

    if failures:

        print(
            "Missing:",
            missing[:20],
        )

        print(
            "Extra:",
            extra[:20],
        )

        raise SystemExit(
            2
        )

    # ======================================================
    # Allocate global pressure array
    # ======================================================

    P = np.empty(
        (
            N_TOTAL,
            N_Y,
        ),
        dtype=np.complex128,
    )

    filled = np.zeros(
        N_TOTAL,
        dtype=bool,
    )

    Y = None

    diagnostics = []

    by_global = (
        index
        .set_index(
            "global_index",
            drop=False,
        )
    )

    # ======================================================
    # Read + validate every slice
    # ======================================================

    for slice_info in (
        manifest.itertuples(
            index=False
        )
    ):

        path = (
            SLICE_DIR
            / slice_info.slice_file
        )

        with np.load(
            path,
            allow_pickle=False,
        ) as z:

            y = np.asarray(
                z["y"],
                dtype=float,
            )

            gids = np.asarray(
                z[
                    "global_index"
                ],
                dtype=int,
            )

            alpha = np.asarray(
                z["alpha"],
                dtype=float,
            )

            cr = np.asarray(
                z["cr"],
                dtype=float,
            )

            ci = np.asarray(
                z["ci"],
                dtype=float,
            )

            p = (
                np.asarray(
                    z[
                        "p_real"
                    ],
                    dtype=float,
                )
                +
                1j
                * np.asarray(
                    z[
                        "p_imag"
                    ],
                    dtype=float,
                )
            )

            parity_err = np.asarray(
                z[
                    "canonical_parity_error"
                ],
                dtype=float,
            )

            center_err = np.asarray(
                z[
                    "center_condition_error"
                ],
                dtype=float,
            )

            anchor_imag = np.asarray(
                z[
                    "phase_anchor_imag_abs"
                ],
                dtype=float,
            )

            anchor_real = np.asarray(
                z[
                    "phase_anchor_real"
                ],
                dtype=float,
            )

            max_abs = np.asarray(
                z[
                    "max_abs_p"
                ],
                dtype=float,
            )

            boundary = np.asarray(
                z[
                    "boundary_amplitude"
                ],
                dtype=float,
            )

            raw_matching = np.asarray(
                z[
                    "raw_matching_residual"
                ],
                dtype=float,
            )

            raw_odd = np.asarray(
                z[
                    "raw_odd_center_error"
                ],
                dtype=float,
            )

            raw_even = np.asarray(
                z[
                    "raw_even_center_error"
                ],
                dtype=float,
            )

            raw_sep = np.asarray(
                z[
                    "raw_parity_separation"
                ],
                dtype=float,
            )

            raw_code = np.asarray(
                z[
                    "raw_preferred_parity_code"
                ],
                dtype=int,
            )

        n = len(
            gids
        )

        if n != int(
            slice_info.n_modes
        ):

            failures.append(
                f"slice {slice_info.slice_id}: "
                f"wrong number of modes."
            )

        if p.shape != (
            n,
            N_Y,
        ):

            failures.append(
                f"slice {slice_info.slice_id}: "
                f"wrong pressure shape {p.shape}."
            )

            continue

        if len(y) != N_Y:

            failures.append(
                f"slice {slice_info.slice_id}: "
                "wrong y-grid length."
            )

            continue

        if Y is None:

            Y = y.copy()

        elif np.max(
            np.abs(
                Y - y
            )
        ) > GRID_TOL:

            failures.append(
                f"slice {slice_info.slice_id}: "
                "inconsistent y grid."
            )

        branch = str(
            slice_info.branch
        )

        expected_parity = (
            "odd"
            if branch == "A"
            else "even"
        )

        for k, gid in enumerate(
            gids
        ):

            if gid not in (
                by_global.index
            ):

                failures.append(
                    f"Unknown global index {gid}."
                )

                continue

            meta = by_global.loc[
                gid
            ]

            mode_row = int(
                meta[
                    "mode_row"
                ]
            )

            if filled[
                mode_row
            ]:

                failures.append(
                    f"Duplicate mode row "
                    f"{mode_row}."
                )

                continue

            if not (
                np.isfinite(
                    p[k].real
                ).all()
                and
                np.isfinite(
                    p[k].imag
                ).all()
            ):

                failures.append(
                    f"Non-finite pressure "
                    f"at index {gid}."
                )

            P[
                mode_row,
                :,
            ] = p[
                k,
                :,
            ]

            filled[
                mode_row
            ] = True

            spectrum_delta = float(
                np.hypot(
                    cr[k]
                    - float(
                        meta[
                            "cr"
                        ]
                    ),
                    ci[k]
                    - float(
                        meta[
                            "ci"
                        ]
                    ),
                )
            )

            if (
                spectrum_delta
                > SPECTRUM_TOL
            ):

                failures.append(
                    f"Spectrum mismatch "
                    f"at index {gid}: "
                    f"{spectrum_delta:.3e}"
                )

            if (
                parity_err[k]
                > PARITY_TOL
            ):

                failures.append(
                    f"Parity failure at "
                    f"{gid}: "
                    f"{parity_err[k]:.3e}"
                )

            if (
                center_err[k]
                > CENTER_TOL
            ):

                failures.append(
                    f"Center-condition failure "
                    f"at {gid}: "
                    f"{center_err[k]:.3e}"
                )

            if (
                abs(
                    max_abs[k]
                    - 1.0
                )
                > NORMALIZATION_TOL
            ):

                failures.append(
                    f"Normalization failure "
                    f"at {gid}."
                )

            if (
                anchor_imag[k]
                > PHASE_TOL
                or anchor_real[k]
                <= 0.0
            ):

                failures.append(
                    f"Phase-anchor failure "
                    f"at {gid}."
                )

            raw_parity = (
                "odd"
                if raw_code[k] == 0
                else
                "even"
                if raw_code[k] == 1
                else
                "unknown"
            )

            diagnostics.append(
                {
                    "mode_row":
                        mode_row,

                    "global_index":
                        int(
                            gid
                        ),

                    "branch":
                        branch,

                    "Mach":
                        float(
                            meta[
                                "Mach"
                            ]
                        ),

                    "alpha":
                        float(
                            alpha[k]
                        ),

                    "cr":
                        float(
                            cr[k]
                        ),

                    "ci":
                        float(
                            ci[k]
                        ),

                    "expected_parity":
                        expected_parity,

                    "raw_preferred_parity":
                        raw_parity,

                    "raw_matching_residual":
                        float(
                            raw_matching[k]
                        ),

                    "raw_odd_center_error":
                        float(
                            raw_odd[k]
                        ),

                    "raw_even_center_error":
                        float(
                            raw_even[k]
                        ),

                    "raw_parity_separation":
                        float(
                            raw_sep[k]
                        ),

                    "canonical_parity_error":
                        float(
                            parity_err[k]
                        ),

                    "center_condition_error":
                        float(
                            center_err[k]
                        ),

                    "phase_anchor_imag_abs":
                        float(
                            anchor_imag[k]
                        ),

                    "phase_anchor_real":
                        float(
                            anchor_real[k]
                        ),

                    "max_abs_p":
                        float(
                            max_abs[k]
                        ),

                    "boundary_amplitude":
                        float(
                            boundary[k]
                        ),

                    "spectrum_delta":
                        spectrum_delta,
                }
            )

    if not filled.all():

        missing_rows = np.where(
            ~filled
        )[0]

        failures.append(
            f"{len(missing_rows)} "
            f"modal rows were not loaded."
        )

    diag = pd.DataFrame(
        diagnostics
    ).sort_values(
        "mode_row"
    )

    diag.to_csv(
        OUTDIR
        / "C11B_MODE_DIAGNOSTICS.csv",
        index=False,
    )

    # ======================================================
    # Hard-invariant summary
    # ======================================================

    print()
    print(
        "=" * 110
    )

    print(
        "HARD MODAL INVARIANTS"
    )

    print(
        "=" * 110
    )

    print(
        "modes loaded =",
        int(
            filled.sum()
        ),
        "/",
        N_TOTAL,
    )

    print(
        "grid points =",
        (
            len(Y)
            if Y is not None
            else 0
        ),
    )

    print(
        "max canonical parity error =",
        float(
            diag[
                "canonical_parity_error"
            ].max()
        ),
    )

    print(
        "max center-condition error =",
        float(
            diag[
                "center_condition_error"
            ].max()
        ),
    )

    print(
        "max phase-anchor imag =",
        float(
            diag[
                "phase_anchor_imag_abs"
            ].max()
        ),
    )

    print(
        "max normalization error =",
        float(
            np.max(
                np.abs(
                    diag[
                        "max_abs_p"
                    ]
                    - 1.0
                )
            )
        ),
    )

    print(
        "max stored-spectrum delta =",
        float(
            diag[
                "spectrum_delta"
            ].max()
        ),
    )

    print(
        "max raw matching residual =",
        float(
            diag[
                "raw_matching_residual"
            ].max()
        ),
    )

    print(
        "median boundary amplitude =",
        float(
            diag[
                "boundary_amplitude"
            ].median()
        ),
    )

    print(
        "max boundary amplitude =",
        float(
            diag[
                "boundary_amplitude"
            ].max()
        ),
    )

    # ======================================================
    # Neighbour continuity
    # ======================================================

    pairs = []

    def append_pairs(
        frame,
        group_cols,
        xcol,
        axis_name,
    ):

        for _, group in frame.groupby(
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

            if len(g) < 2:
                continue

            for j in range(
                len(g) - 1
            ):

                a = g.iloc[
                    j
                ]

                b = g.iloc[
                    j + 1
                ]

                ia = int(
                    a[
                        "mode_row"
                    ]
                )

                ib = int(
                    b[
                        "mode_row"
                    ]
                )

                overlap, rel_l2 = (
                    pressure_metrics(
                        P[
                            ia
                        ],
                        P[
                            ib
                        ],
                    )
                )

                cross_sonic = bool(
                    (
                        float(
                            a[
                                "Mach"
                            ]
                        )
                        < 1.0
                    )
                    and
                    (
                        float(
                            b[
                                "Mach"
                            ]
                        )
                        >= 1.0
                    )
                )

                pairs.append(
                    {
                        "branch":
                            str(
                                a[
                                    "branch"
                                ]
                            ),

                        "axis":
                            axis_name,

                        "global_index_1":
                            int(
                                a[
                                    "global_index"
                                ]
                            ),

                        "global_index_2":
                            int(
                                b[
                                    "global_index"
                                ]
                            ),

                        "Mach_1":
                            float(
                                a[
                                    "Mach"
                                ]
                            ),

                        "Mach_2":
                            float(
                                b[
                                    "Mach"
                                ]
                            ),

                        "alpha_1":
                            float(
                                a[
                                    "alpha"
                                ]
                            ),

                        "alpha_2":
                            float(
                                b[
                                    "alpha"
                                ]
                            ),

                        "delta_parameter":
                            float(
                                b[
                                    xcol
                                ]
                                - a[
                                    xcol
                                ]
                            ),

                        "pressure_overlap":
                            overlap,

                        "aligned_pressure_rel_l2":
                            rel_l2,

                        "cross_sonic":
                            cross_sonic,
                    }
                )

    append_pairs(
        index,
        [
            "branch",
            "Mach",
        ],
        "alpha",
        "alpha",
    )

    append_pairs(
        index,
        [
            "branch",
            "alpha",
        ],
        "Mach",
        "Mach",
    )

    pair_df = pd.DataFrame(
        pairs
    )

    pair_df[
        "warning_flag"
    ] = (
        pair_df[
            "pressure_overlap"
        ]
        < CONTINUITY_WARN_OVERLAP
    )

    pair_df[
        "review_flag"
    ] = (
        pair_df[
            "pressure_overlap"
        ]
        < CONTINUITY_REVIEW_OVERLAP
    )

    pair_df.to_csv(
        OUTDIR
        / "C11B_CONTINUITY_PAIRS.csv",
        index=False,
    )

    summary = (
        pair_df.groupby(
            [
                "branch",
                "axis",
            ]
        )
        .agg(
            n_pairs=(
                "pressure_overlap",
                "size",
            ),

            min_overlap=(
                "pressure_overlap",
                "min",
            ),

            p01_overlap=(
                "pressure_overlap",
                lambda x:
                    x.quantile(
                        0.01
                    ),
            ),

            p05_overlap=(
                "pressure_overlap",
                lambda x:
                    x.quantile(
                        0.05
                    ),
            ),

            median_overlap=(
                "pressure_overlap",
                "median",
            ),

            p95_rel_l2=(
                "aligned_pressure_rel_l2",
                lambda x:
                    x.quantile(
                        0.95
                    ),
            ),

            max_rel_l2=(
                "aligned_pressure_rel_l2",
                "max",
            ),

            n_warning=(
                "warning_flag",
                "sum",
            ),

            n_review=(
                "review_flag",
                "sum",
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTDIR
        / "C11B_CONTINUITY_SUMMARY.csv",
        index=False,
    )

    worst = (
        pair_df.sort_values(
            "pressure_overlap"
        )
        .head(200)
    )

    worst.to_csv(
        OUTDIR
        / "C11B_CONTINUITY_WORST200.csv",
        index=False,
    )

    review = pair_df[
        pair_df[
            "review_flag"
        ]
    ].copy()

    review.to_csv(
        OUTDIR
        / "C11B_CONTINUITY_REVIEW.csv",
        index=False,
    )

    sonic = pair_df[
        pair_df[
            "cross_sonic"
        ]
    ].copy()

    sonic.to_csv(
        OUTDIR
        / "C11B_SONIC_MODE_CONTINUITY.csv",
        index=False,
    )

    print()
    print(
        "=" * 110
    )

    print(
        "MODE CONTINUITY"
    )

    print(
        "=" * 110
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print()

    print(
        "total neighbour pairs =",
        len(
            pair_df
        ),
    )

    print(
        "overlap < 0.95 warnings =",
        int(
            pair_df[
                "warning_flag"
            ].sum()
        ),
    )

    print(
        "overlap < 0.90 review =",
        int(
            pair_df[
                "review_flag"
            ].sum()
        ),
    )

    if len(
        sonic
    ):

        print(
            "sonic-crossing pairs =",
            len(
                sonic
            ),
        )

        print(
            "minimum sonic overlap =",
            float(
                sonic[
                    "pressure_overlap"
                ].min()
            ),
        )

    # ======================================================
    # Verdict
    # ======================================================

    if failures:

        status = "FAIL"

    elif len(
        review
    ):

        status = "REVIEW_REQUIRED"

    else:

        status = "PASS"

    result = {
        "stage":
            "C11b_global_pressure_mode_audit",

        "status":
            status,

        "n_modes":
            int(
                filled.sum()
            ),

        "n_y":
            int(
                len(Y)
                if Y is not None
                else 0
            ),

        "max_canonical_parity_error":
            float(
                diag[
                    "canonical_parity_error"
                ].max()
            ),

        "max_center_condition_error":
            float(
                diag[
                    "center_condition_error"
                ].max()
            ),

        "max_phase_anchor_imag":
            float(
                diag[
                    "phase_anchor_imag_abs"
                ].max()
            ),

        "max_normalization_error":
            float(
                np.max(
                    np.abs(
                        diag[
                            "max_abs_p"
                        ]
                        - 1.0
                    )
                )
            ),

        "max_spectrum_delta":
            float(
                diag[
                    "spectrum_delta"
                ].max()
            ),

        "max_raw_matching_residual":
            float(
                diag[
                    "raw_matching_residual"
                ].max()
            ),

        "median_boundary_amplitude":
            float(
                diag[
                    "boundary_amplitude"
                ].median()
            ),

        "max_boundary_amplitude":
            float(
                diag[
                    "boundary_amplitude"
                ].max()
            ),

        "n_continuity_pairs":
            int(
                len(
                    pair_df
                )
            ),

        "n_overlap_below_0p95":
            int(
                pair_df[
                    "warning_flag"
                ].sum()
            ),

        "n_overlap_below_0p90":
            int(
                pair_df[
                    "review_flag"
                ].sum()
            ),

        "min_global_overlap":
            float(
                pair_df[
                    "pressure_overlap"
                ].min()
            ),

        "n_sonic_pairs":
            int(
                len(
                    sonic
                )
            ),

        "min_sonic_overlap":
            (
                float(
                    sonic[
                        "pressure_overlap"
                    ].min()
                )
                if len(
                    sonic
                )
                else None
            ),

        "hard_failures":
            failures,
    }

    (
        OUTDIR
        / "C11B_STATUS.json"
    ).write_text(
        json.dumps(
            result,
            indent=2,
        )
        + "\n"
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
            result,
            indent=2,
        )
    )

    if failures:

        raise SystemExit(
            2
        )


if __name__ == "__main__":
    main()
