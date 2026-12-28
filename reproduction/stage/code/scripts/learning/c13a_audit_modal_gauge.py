#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

MODAL_INDEX = (
    ROOT
    / "classical_ref/modal/C11/"
    / "C11_MODAL_INDEX.csv"
)

SLICE_MANIFEST = (
    ROOT
    / "classical_ref/modal/C11/"
    / "C11_MODAL_SLICE_MANIFEST.csv"
)

SLICE_DIR = (
    ROOT
    / "classical_ref/modal/C11/slices"
)

OUTDIR = (
    ROOT
    / "results/learning/global_pinn/C13a"
)

GAUGE_REFERENCE = 1.0

# Search only in the physically useful central region.
# For branch A, y=0 is forbidden anyway because p is odd.
SCAN_Y_MIN = 0.20
SCAN_Y_MAX = 3.00

EXPECTED_MODES = 9212
EXPECTED_NY = 751


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    index = pd.read_csv(
        MODAL_INDEX,
        low_memory=False,
    )

    manifest = pd.read_csv(
        SLICE_MANIFEST,
        low_memory=False,
    )

    if len(index) != EXPECTED_MODES:

        raise RuntimeError(
            f"Expected {EXPECTED_MODES} modal index rows, "
            f"got {len(index)}"
        )

    gid_to_branch = dict(
        zip(
            index["global_index"].astype(int),
            index["branch"].astype(str),
        )
    )

    modes = {
        "A": [],
        "B": [],
    }

    gids = {
        "A": [],
        "B": [],
    }

    y_ref = None

    for row in manifest.itertuples(
        index=False
    ):

        path = (
            SLICE_DIR
            / str(row.slice_file)
        )

        if not path.exists():
            raise FileNotFoundError(
                path
            )

        with np.load(
            path,
            allow_pickle=False,
        ) as z:

            y = np.asarray(
                z["y"],
                dtype=float,
            )

            global_index = np.atleast_1d(
                np.asarray(
                    z["global_index"],
                    dtype=int,
                )
            ).reshape(-1)

            pr = np.asarray(
                z["p_real"],
                dtype=float,
            )

            pi = np.asarray(
                z["p_imag"],
                dtype=float,
            )

        if len(y) != EXPECTED_NY:

            raise RuntimeError(
                f"{path}: y-size={len(y)}, "
                f"expected={EXPECTED_NY}"
            )

        if y_ref is None:

            y_ref = y.copy()

        elif not np.allclose(
            y,
            y_ref,
            atol=1e-14,
            rtol=0.0,
        ):

            raise RuntimeError(
                f"Inconsistent y-grid in {path}"
            )

        if pr.ndim == 1:
            pr = pr[None, :]

        if pi.ndim == 1:
            pi = pi[None, :]

        P = (
            pr
            + 1j * pi
        )

        if P.shape != (
            len(global_index),
            EXPECTED_NY,
        ):

            raise RuntimeError(
                f"{path}: unexpected P shape {P.shape}"
            )

        for k, gid in enumerate(
            global_index
        ):

            gid = int(gid)

            if gid not in gid_to_branch:

                raise RuntimeError(
                    f"Unknown global_index={gid}"
                )

            branch = gid_to_branch[
                gid
            ]

            modes[
                branch
            ].append(
                P[k]
            )

            gids[
                branch
            ].append(
                gid
            )

    for branch in [
        "A",
        "B",
    ]:

        modes[
            branch
        ] = np.asarray(
            modes[branch],
            dtype=np.complex128,
        )

        gids[
            branch
        ] = np.asarray(
            gids[branch],
            dtype=int,
        )

    if (
        len(modes["A"])
        != 3809
        or
        len(modes["B"])
        != 5403
    ):

        raise RuntimeError(
            "Unexpected branch mode counts: "
            f"A={len(modes['A'])}, "
            f"B={len(modes['B'])}"
        )

    # -----------------------------------------------------
    # Verify canonical normalization max |p| = 1
    # -----------------------------------------------------

    normalization = {}

    for branch in [
        "A",
        "B",
    ]:

        max_abs = np.max(
            np.abs(
                modes[branch]
            ),
            axis=1,
        )

        normalization[
            branch
        ] = {
            "max_abs_error":
                float(
                    np.max(
                        np.abs(
                            max_abs
                            - 1.0
                        )
                    )
                )
        }

    # -----------------------------------------------------
    # Locate y = 1 exactly
    # -----------------------------------------------------

    i_gauge = int(
        np.argmin(
            np.abs(
                y_ref
                - GAUGE_REFERENCE
            )
        )
    )

    y_gauge_actual = float(
        y_ref[
            i_gauge
        ]
    )

    if abs(
        y_gauge_actual
        - GAUGE_REFERENCE
    ) > 1e-12:

        raise RuntimeError(
            "y=1 is not present exactly on C11 grid: "
            f"nearest={y_gauge_actual}"
        )

    gauge_one_summary = {}

    for branch in [
        "A",
        "B",
    ]:

        values = modes[
            branch
        ][
            :,
            i_gauge,
        ]

        amp = np.abs(
            values
        )

        gauge_one_summary[
            branch
        ] = {
            "n":
                int(
                    len(amp)
                ),

            "min_abs_p":
                float(
                    np.min(
                        amp
                    )
                ),

            "p01_abs_p":
                float(
                    np.quantile(
                        amp,
                        0.01,
                    )
                ),

            "p05_abs_p":
                float(
                    np.quantile(
                        amp,
                        0.05,
                    )
                ),

            "median_abs_p":
                float(
                    np.median(
                        amp
                    )
                ),

            "max_abs_p":
                float(
                    np.max(
                        amp
                    )
                ),

            "n_below_0p01":
                int(
                    np.sum(
                        amp < 0.01
                    )
                ),

            "n_below_0p05":
                int(
                    np.sum(
                        amp < 0.05
                    )
                ),

            "n_below_0p10":
                int(
                    np.sum(
                        amp < 0.10
                    )
                ),

            "n_below_0p20":
                int(
                    np.sum(
                        amp < 0.20
                    )
                ),

            "max_abs_imag":
                float(
                    np.max(
                        np.abs(
                            values.imag
                        )
                    )
                ),

            "min_real":
                float(
                    np.min(
                        values.real
                    )
                ),
        }

    # -----------------------------------------------------
    # Scan candidate gauge locations
    # -----------------------------------------------------

    scan_mask = (
        (y_ref >= SCAN_Y_MIN)
        &
        (y_ref <= SCAN_Y_MAX)
    )

    scan_indices = np.flatnonzero(
        scan_mask
    )

    records = []

    for branch in [
        "A",
        "B",
    ]:

        P = modes[
            branch
        ]

        for iy in scan_indices:

            amp = np.abs(
                P[
                    :,
                    iy,
                ]
            )

            records.append(
                {
                    "branch":
                        branch,

                    "y":
                        float(
                            y_ref[
                                iy
                            ]
                        ),

                    "min_abs_p":
                        float(
                            np.min(
                                amp
                            )
                        ),

                    "p01_abs_p":
                        float(
                            np.quantile(
                                amp,
                                0.01,
                            )
                        ),

                    "p05_abs_p":
                        float(
                            np.quantile(
                                amp,
                                0.05,
                            )
                        ),

                    "median_abs_p":
                        float(
                            np.median(
                                amp
                            )
                        ),

                    "n_below_0p05":
                        int(
                            np.sum(
                                amp < 0.05
                            )
                        ),

                    "n_below_0p10":
                        int(
                            np.sum(
                                amp < 0.10
                            )
                        ),
                }
            )

    scan = pd.DataFrame(
        records
    )

    scan.to_csv(
        OUTDIR
        / "C13A_GAUGE_SCAN.csv",
        index=False,
    )

    recommendations = {}

    for branch in [
        "A",
        "B",
    ]:

        g = scan[
            scan["branch"]
            == branch
        ].copy()

        best_min = (
            g.sort_values(
                [
                    "min_abs_p",
                    "p01_abs_p",
                    "median_abs_p",
                ],
                ascending=[
                    False,
                    False,
                    False,
                ],
            )
            .iloc[0]
        )

        best_p01 = (
            g.sort_values(
                [
                    "p01_abs_p",
                    "min_abs_p",
                    "median_abs_p",
                ],
                ascending=[
                    False,
                    False,
                    False,
                ],
            )
            .iloc[0]
        )

        recommendations[
            branch
        ] = {
            "best_by_min":
                {
                    "y":
                        float(
                            best_min[
                                "y"
                            ]
                        ),

                    "min_abs_p":
                        float(
                            best_min[
                                "min_abs_p"
                            ]
                        ),

                    "p01_abs_p":
                        float(
                            best_min[
                                "p01_abs_p"
                            ]
                        ),
                },

            "best_by_p01":
                {
                    "y":
                        float(
                            best_p01[
                                "y"
                            ]
                        ),

                    "min_abs_p":
                        float(
                            best_p01[
                                "min_abs_p"
                            ]
                        ),

                    "p01_abs_p":
                        float(
                            best_p01[
                                "p01_abs_p"
                            ]
                        ),
                },
        }

    status = {
        "stage":
            "C13a_modal_gauge_audit",

        "status":
            "PASS",

        "n_modes":
            EXPECTED_MODES,

        "n_A":
            int(
                len(
                    modes["A"]
                )
            ),

        "n_B":
            int(
                len(
                    modes["B"]
                )
            ),

        "n_y":
            int(
                len(
                    y_ref
                )
            ),

        "reference_gauge_y":
            GAUGE_REFERENCE,

        "normalization":
            normalization,

        "gauge_y1":
            gauge_one_summary,

        "scan_range":
            [
                SCAN_Y_MIN,
                SCAN_Y_MAX,
            ],

        "recommendations":
            recommendations,

        "hard_gauge_selected":
            False,
    }

    (
        OUTDIR
        / "C13A_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print(
        "=" * 110
    )

    print(
        "C13a — MODAL GAUGE AUDIT"
    )

    print(
        "=" * 110
    )

    print()

    print(
        "Gauge y=1:"
    )

    for branch in [
        "A",
        "B",
    ]:

        s = gauge_one_summary[
            branch
        ]

        print(
            f"{branch}: "
            f"min={s['min_abs_p']:.8e} | "
            f"p01={s['p01_abs_p']:.8e} | "
            f"p05={s['p05_abs_p']:.8e} | "
            f"median={s['median_abs_p']:.8e} | "
            f"<0.05={s['n_below_0p05']} | "
            f"<0.10={s['n_below_0p10']} | "
            f"max|Im|={s['max_abs_imag']:.3e} | "
            f"min Re={s['min_real']:.8e}"
        )

    print()

    print(
        "Best gauge locations:"
    )

    for branch in [
        "A",
        "B",
    ]:

        print(
            branch,
            json.dumps(
                recommendations[
                    branch
                ],
                indent=2,
            ),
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
