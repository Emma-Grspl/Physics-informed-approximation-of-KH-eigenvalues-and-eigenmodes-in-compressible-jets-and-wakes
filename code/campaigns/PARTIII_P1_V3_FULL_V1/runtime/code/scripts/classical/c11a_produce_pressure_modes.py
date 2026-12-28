#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from base_flows.profiles import (
    BickleyJet,
)

from classical_solver.riccati_shooting import (
    SolverSettings,
)

from classical_solver.modal_reconstruction import (
    integrate_branch,
    reconstruct_mode,
)

from classical_solver.mode_symmetry import (
    classify_pressure_parity_from_center,
    symmetrize_mode_from_positive_half,
)


ROOT = Path(__file__).resolve().parents[3]

SPECTRUM_FILE = (
    ROOT
    / "classical_ref/spectral/C10/"
    / "reference_jet_all_full.csv"
)

MANIFEST_FILE = (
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
    / "modal_production/slices"
)

FLOW = BickleyJet()

METHOD = "DOP853"

SETTINGS = SolverSettings(
    name="C11_modal_final",
    extent=15.0,
    matching_y=1.0,
    max_step=0.4,
    rtol=1.0e-12,
    atol=1.0e-14,
)

OUTPUT_DY = 0.04

EXPECTED_Y = np.linspace(
    -15.0,
    15.0,
    751,
)


def parse_args():

    p = argparse.ArgumentParser()

    group = p.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--task",
        type=int,
    )

    group.add_argument(
        "--slice-id",
        type=int,
    )

    p.add_argument(
        "--slices-per-task",
        type=int,
        default=2,
    )

    p.add_argument(
        "--resume",
        action="store_true",
    )

    return p.parse_args()


def canonicalize(
    frame,
    expected_parity,
):

    frame = (
        frame.sort_values(
            "y"
        )
        .reset_index(
            drop=True
        )
    )

    y = frame[
        "y"
    ].to_numpy(
        dtype=float
    )

    if len(y) != 751:

        raise RuntimeError(
            f"Expected 751 y points, got {len(y)}."
        )

    if np.max(
        np.abs(
            y - EXPECTED_Y
        )
    ) > 1e-10:

        raise RuntimeError(
            "Unexpected modal y-grid."
        )

    p = (
        frame[
            "p_real"
        ].to_numpy(
            dtype=float
        )
        +
        1j
        * frame[
            "p_imag"
        ].to_numpy(
            dtype=float
        )
    )

    dp = (
        frame[
            "pprime_real"
        ].to_numpy(
            dtype=float
        )
        +
        1j
        * frame[
            "pprime_imag"
        ].to_numpy(
            dtype=float
        )
    )

    if not (
        np.isfinite(
            p.real
        ).all()
        and
        np.isfinite(
            p.imag
        ).all()
        and
        np.isfinite(
            dp.real
        ).all()
        and
        np.isfinite(
            dp.imag
        ).all()
    ):
        raise RuntimeError(
            "Non-finite pressure mode."
        )

    # ------------------------------------------------------
    # Canonical phase:
    # p(y_match=1) must be real and positive.
    # ------------------------------------------------------

    j_anchor = int(
        np.argmin(
            np.abs(
                y - 1.0
            )
        )
    )

    if abs(
        y[
            j_anchor
        ]
        - 1.0
    ) > 1e-10:

        raise RuntimeError(
            "y=1 phase anchor absent."
        )

    if abs(
        p[
            j_anchor
        ]
    ) < 1e-14:

        raise RuntimeError(
            "Pressure vanishes at phase anchor."
        )

    phase = np.angle(
        p[
            j_anchor
        ]
    )

    rotation = np.exp(
        -1j * phase
    )

    p = (
        p
        * rotation
    )

    dp = (
        dp
        * rotation
    )

    if (
        p[
            j_anchor
        ].real
        < 0.0
    ):

        p = -p
        dp = -dp

    # ------------------------------------------------------
    # Canonical amplitude:
    # max_y |p| = 1.
    # ------------------------------------------------------

    p_scale = float(
        np.max(
            np.abs(
                p
            )
        )
    )

    if (
        not np.isfinite(
            p_scale
        )
        or p_scale <= 0.0
    ):

        raise RuntimeError(
            "Invalid pressure normalization."
        )

    p = (
        p
        / p_scale
    )

    dp = (
        dp
        / p_scale
    )

    # ------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------

    if expected_parity == "odd":

        parity_error = float(
            np.max(
                np.abs(
                    p
                    + p[
                        ::-1
                    ]
                )
            )
        )

    elif expected_parity == "even":

        parity_error = float(
            np.max(
                np.abs(
                    p
                    - p[
                        ::-1
                    ]
                )
            )
        )

    else:

        raise ValueError(
            expected_parity
        )

    j0 = int(
        np.argmin(
            np.abs(
                y
            )
        )
    )

    if abs(
        y[
            j0
        ]
    ) > 1e-12:

        raise RuntimeError(
            "y=0 absent from modal grid."
        )

    if expected_parity == "odd":

        center_condition_error = float(
            abs(
                p[
                    j0
                ]
            )
        )

    else:

        dp_scale = max(
            float(
                np.max(
                    np.abs(
                        dp
                    )
                )
            ),
            1e-300,
        )

        center_condition_error = float(
            abs(
                dp[
                    j0
                ]
            )
            / dp_scale
        )

    boundary_amplitude = float(
        max(
            abs(
                p[0]
            ),
            abs(
                p[-1]
            ),
        )
    )

    anchor_imag = float(
        abs(
            p[
                j_anchor
            ].imag
        )
    )

    anchor_real = float(
        p[
            j_anchor
        ].real
    )

    max_abs_p = float(
        np.max(
            np.abs(
                p
            )
        )
    )

    return {
        "y":
            y,

        "p":
            p,

        "dp":
            dp,

        "parity_error":
            parity_error,

        "center_condition_error":
            center_condition_error,

        "boundary_amplitude":
            boundary_amplitude,

        "phase_anchor_imag_abs":
            anchor_imag,

        "phase_anchor_real":
            anchor_real,

        "max_abs_p":
            max_abs_p,

        "precanonical_scale":
            p_scale,
    }


def produce_slice(
    slice_info,
    spectrum,
    index,
    resume,
):

    slice_id = int(
        slice_info[
            "slice_id"
        ]
    )

    branch = str(
        slice_info[
            "branch"
        ]
    )

    expected_parity = (
        "odd"
        if branch == "A"
        else "even"
    )

    filename = str(
        slice_info[
            "slice_file"
        ]
    )

    outfile = (
        OUTDIR
        / filename
    )

    if (
        resume
        and outfile.exists()
    ):

        print(
            f"SKIP existing slice "
            f"{slice_id}: {outfile.name}"
        )

        return

    rows = index[
        index[
            "slice_id"
        ]
        == slice_id
    ].sort_values(
        "row_in_slice"
    )

    if len(rows) != int(
        slice_info[
            "n_modes"
        ]
    ):

        raise RuntimeError(
            "Slice/index size mismatch."
        )

    n_modes = len(
        rows
    )

    p_real = np.empty(
        (
            n_modes,
            751,
        ),
        dtype=np.float64,
    )

    p_imag = np.empty_like(
        p_real
    )

    raw_matching_residual = np.empty(
        n_modes,
        dtype=np.float64,
    )

    raw_odd_center_error = np.empty(
        n_modes,
        dtype=np.float64,
    )

    raw_even_center_error = np.empty(
        n_modes,
        dtype=np.float64,
    )

    raw_parity_separation = np.empty(
        n_modes,
        dtype=np.float64,
    )

    raw_preferred_parity_code = np.empty(
        n_modes,
        dtype=np.int8,
    )

    parity_error = np.empty(
        n_modes,
        dtype=np.float64,
    )

    center_condition_error = np.empty(
        n_modes,
        dtype=np.float64,
    )

    boundary_amplitude = np.empty(
        n_modes,
        dtype=np.float64,
    )

    phase_anchor_imag_abs = np.empty(
        n_modes,
        dtype=np.float64,
    )

    phase_anchor_real = np.empty(
        n_modes,
        dtype=np.float64,
    )

    max_abs_p = np.empty(
        n_modes,
        dtype=np.float64,
    )

    precanonical_scale = np.empty(
        n_modes,
        dtype=np.float64,
    )

    global_indices = []
    alphas = []
    crs = []
    cis = []

    y_ref = None

    print()
    print(
        "=" * 110
    )

    print(
        f"SLICE {slice_id} "
        f"branch={branch} "
        f"M={float(slice_info['Mach']):.6f} "
        f"n={n_modes}"
    )

    print(
        "=" * 110
    )

    for k, idxrow in enumerate(
        rows.itertuples(
            index=False
        )
    ):

        global_index = int(
            idxrow.global_index
        )

        spec = spectrum[
            spectrum[
                "global_index"
            ]
            == global_index
        ]

        if len(spec) != 1:

            raise RuntimeError(
                f"Cannot locate spectral point "
                f"{global_index}."
            )

        spec = spec.iloc[
            0
        ]

        Mach = float(
            spec[
                "Mach"
            ]
        )

        alpha = float(
            spec[
                "alpha"
            ]
        )

        cr = float(
            spec[
                "cr_final"
            ]
        )

        ci = float(
            spec[
                "ci_final"
            ]
        )

        c = complex(
            cr,
            ci,
        )

        print(
            f"[{k + 1:4d}/{n_modes:4d}] "
            f"idx={global_index:4d} "
            f"alpha={alpha:.6f}"
        )

        left = integrate_branch(
            side="left",
            Mach=Mach,
            alpha=alpha,
            c=c,
            settings=SETTINGS,
            output_dy=OUTPUT_DY,
            method=METHOD,
            base_flow=FLOW,
        )

        right = integrate_branch(
            side="right",
            Mach=Mach,
            alpha=alpha,
            c=c,
            settings=SETTINGS,
            output_dy=OUTPUT_DY,
            method=METHOD,
            base_flow=FLOW,
        )

        raw, matching = (
            reconstruct_mode(
                left,
                right,
            )
        )

        raw_parity = (
            classify_pressure_parity_from_center(
                raw
            )
        )

        canonical_frame = (
            symmetrize_mode_from_positive_half(
                raw,
                parity=expected_parity,
            )
        )

        canonical = canonicalize(
            canonical_frame,
            expected_parity,
        )

        if y_ref is None:

            y_ref = canonical[
                "y"
            ].copy()

        elif np.max(
            np.abs(
                y_ref
                - canonical[
                    "y"
                ]
            )
        ) > 1e-12:

            raise RuntimeError(
                "Inconsistent y grids inside slice."
            )

        p = canonical[
            "p"
        ]

        p_real[
            k,
            :,
        ] = p.real

        p_imag[
            k,
            :,
        ] = p.imag

        raw_matching_residual[
            k
        ] = float(
            matching[
                "complex_gamma_mismatch_at_match"
            ]
        )

        raw_odd_center_error[
            k
        ] = float(
            raw_parity[
                "odd_center_error"
            ]
        )

        raw_even_center_error[
            k
        ] = float(
            raw_parity[
                "even_center_error"
            ]
        )

        raw_parity_separation[
            k
        ] = float(
            raw_parity[
                "separation_ratio"
            ]
        )

        preferred = str(
            raw_parity[
                "preferred_parity"
            ]
        )

        raw_preferred_parity_code[
            k
        ] = (
            0
            if preferred == "odd"
            else
            1
            if preferred == "even"
            else
            -1
        )

        parity_error[
            k
        ] = canonical[
            "parity_error"
        ]

        center_condition_error[
            k
        ] = canonical[
            "center_condition_error"
        ]

        boundary_amplitude[
            k
        ] = canonical[
            "boundary_amplitude"
        ]

        phase_anchor_imag_abs[
            k
        ] = canonical[
            "phase_anchor_imag_abs"
        ]

        phase_anchor_real[
            k
        ] = canonical[
            "phase_anchor_real"
        ]

        max_abs_p[
            k
        ] = canonical[
            "max_abs_p"
        ]

        precanonical_scale[
            k
        ] = canonical[
            "precanonical_scale"
        ]

        global_indices.append(
            global_index
        )

        alphas.append(
            alpha
        )

        crs.append(
            cr
        )

        cis.append(
            ci
        )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        outfile,

        y=y_ref,

        global_index=np.asarray(
            global_indices,
            dtype=np.int64,
        ),

        branch=np.asarray(
            branch
        ),

        Mach=np.asarray(
            float(
                slice_info[
                    "Mach"
                ]
            ),
            dtype=np.float64,
        ),

        alpha=np.asarray(
            alphas,
            dtype=np.float64,
        ),

        cr=np.asarray(
            crs,
            dtype=np.float64,
        ),

        ci=np.asarray(
            cis,
            dtype=np.float64,
        ),

        p_real=p_real,

        p_imag=p_imag,

        raw_matching_residual=(
            raw_matching_residual
        ),

        raw_odd_center_error=(
            raw_odd_center_error
        ),

        raw_even_center_error=(
            raw_even_center_error
        ),

        raw_parity_separation=(
            raw_parity_separation
        ),

        raw_preferred_parity_code=(
            raw_preferred_parity_code
        ),

        canonical_parity_error=(
            parity_error
        ),

        center_condition_error=(
            center_condition_error
        ),

        boundary_amplitude=(
            boundary_amplitude
        ),

        phase_anchor_imag_abs=(
            phase_anchor_imag_abs
        ),

        phase_anchor_real=(
            phase_anchor_real
        ),

        max_abs_p=max_abs_p,

        precanonical_scale=(
            precanonical_scale
        ),
    )

    print(
        "WROTE",
        outfile,
    )


def main():

    args = parse_args()

    spectrum = pd.read_csv(
        SPECTRUM_FILE
    )

    manifest = pd.read_csv(
        MANIFEST_FILE
    )

    index = pd.read_csv(
        INDEX_FILE
    )

    if args.slice_id is not None:

        selected = manifest[
            manifest[
                "slice_id"
            ]
            == args.slice_id
        ]

        if len(selected) != 1:

            raise RuntimeError(
                f"Unknown slice id "
                f"{args.slice_id}."
            )

    else:

        start = (
            args.task
            * args.slices_per_task
        )

        stop = min(
            start
            + args.slices_per_task,
            len(manifest),
        )

        if start >= len(
            manifest
        ):

            raise RuntimeError(
                "Task outside manifest."
            )

        selected = manifest.iloc[
            start:stop
        ]

    for _, slice_info in (
        selected.iterrows()
    ):

        produce_slice(
            slice_info,
            spectrum,
            index,
            args.resume,
        )


if __name__ == "__main__":
    main()
