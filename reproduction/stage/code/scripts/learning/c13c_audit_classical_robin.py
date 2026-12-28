#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SPECTRUM = (
    ROOT
    / "classical_ref/spectral/C11/"
    / "reference_jet_all_full.csv"
)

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
    / "results/learning/global_pinn/C13c"
)

EXPECTED_N = 9212
EXPECTED_NY = 751

EPS = 1e-14


def derivative_left_4th(
    f,
    h,
):
    # Fourth-order forward derivative:
    #
    # f'(x0) =
    # (-25 f0 + 48 f1 - 36 f2 + 16 f3 - 3 f4)
    # / (12 h)

    return (
        -25.0 * f[:, 0]
        + 48.0 * f[:, 1]
        - 36.0 * f[:, 2]
        + 16.0 * f[:, 3]
        - 3.0 * f[:, 4]
    ) / (
        12.0 * h
    )


def derivative_right_4th(
    f,
    h,
):
    # Fourth-order backward derivative:
    #
    # f'(xN) =
    # (25 fN - 48 fN-1 + 36 fN-2
    #  -16 fN-3 + 3 fN-4) / (12 h)

    return (
        25.0 * f[:, -1]
        - 48.0 * f[:, -2]
        + 36.0 * f[:, -3]
        - 16.0 * f[:, -4]
        + 3.0 * f[:, -5]
    ) / (
        12.0 * h
    )


def decaying_kappa(
    M,
    alpha,
    cr,
    ci,
):

    c = (
        cr
        + 1j * ci
    )

    z = (
        1.0
        - M * M * c * c
    )

    root = np.sqrt(
        z.astype(
            np.complex128
        )
    )

    # Explicitly enforce the decaying branch:
    # Re(kappa) >= 0.
    flip = (
        root.real < 0.0
    )

    root[
        flip
    ] *= -1.0

    return (
        alpha
        * root
    )


def summarize(
    df,
    branch,
    side,
):

    g = df[
        df["branch"]
        == branch
    ]

    if side == "right":

        abs_col = (
            "robin_abs_right"
        )

        scaled_col = (
            "robin_scaled_right"
        )

    else:

        abs_col = (
            "robin_abs_left"
        )

        scaled_col = (
            "robin_scaled_left"
        )

    return {
        "branch":
            branch,

        "side":
            side,

        "n":
            int(
                len(g)
            ),

        "abs_mean":
            float(
                g[
                    abs_col
                ].mean()
            ),

        "abs_p50":
            float(
                g[
                    abs_col
                ].quantile(
                    0.50
                )
            ),

        "abs_p95":
            float(
                g[
                    abs_col
                ].quantile(
                    0.95
                )
            ),

        "abs_p99":
            float(
                g[
                    abs_col
                ].quantile(
                    0.99
                )
            ),

        "abs_max":
            float(
                g[
                    abs_col
                ].max()
            ),

        "scaled_mean":
            float(
                g[
                    scaled_col
                ].mean()
            ),

        "scaled_p50":
            float(
                g[
                    scaled_col
                ].quantile(
                    0.50
                )
            ),

        "scaled_p95":
            float(
                g[
                    scaled_col
                ].quantile(
                    0.95
                )
            ),

        "scaled_p99":
            float(
                g[
                    scaled_col
                ].quantile(
                    0.99
                )
            ),

        "scaled_max":
            float(
                g[
                    scaled_col
                ].max()
            ),
    }


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    spectral = pd.read_csv(
        SPECTRUM,
        low_memory=False,
    )

    modal_index = pd.read_csv(
        MODAL_INDEX,
        low_memory=False,
    )

    manifest = pd.read_csv(
        SLICE_MANIFEST,
        low_memory=False,
    )

    if len(spectral) != EXPECTED_N:

        raise RuntimeError(
            f"Expected {EXPECTED_N} spectral rows, "
            f"got {len(spectral)}"
        )

    if len(modal_index) != EXPECTED_N:

        raise RuntimeError(
            f"Expected {EXPECTED_N} modal rows, "
            f"got {len(modal_index)}"
        )

    meta = spectral[
        [
            "global_index",
            "branch",
            "Mach",
            "alpha",
            "cr_final",
            "ci_final",
        ]
    ].copy()

    meta = meta.set_index(
        "global_index"
    )

    records = []

    y_reference = None

    for row in manifest.itertuples(
        index=False
    ):

        path = (
            SLICE_DIR
            / str(
                row.slice_file
            )
        )

        with np.load(
            path,
            allow_pickle=False,
        ) as z:

            y = np.asarray(
                z["y"],
                dtype=float,
            )

            gids = np.atleast_1d(
                np.asarray(
                    z[
                        "global_index"
                    ],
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
                f"{path}: "
                f"ny={len(y)}"
            )

        if y_reference is None:

            y_reference = (
                y.copy()
            )

        elif not np.allclose(
            y,
            y_reference,
            rtol=0.0,
            atol=1e-14,
        ):

            raise RuntimeError(
                f"{path}: "
                "inconsistent y-grid"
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
            len(gids),
            EXPECTED_NY,
        ):

            raise RuntimeError(
                f"{path}: "
                f"bad P shape {P.shape}"
            )

        h = float(
            y[1] - y[0]
        )

        if not np.allclose(
            np.diff(y),
            h,
            rtol=0.0,
            atol=1e-14,
        ):

            raise RuntimeError(
                "C11 y-grid is not uniform"
            )

        py_left = (
            derivative_left_4th(
                P,
                h,
            )
        )

        py_right = (
            derivative_right_4th(
                P,
                h,
            )
        )

        m = meta.loc[
            gids
        ]

        M = m[
            "Mach"
        ].to_numpy(
            dtype=float
        )

        alpha = m[
            "alpha"
        ].to_numpy(
            dtype=float
        )

        cr = m[
            "cr_final"
        ].to_numpy(
            dtype=float
        )

        ci = m[
            "ci_final"
        ].to_numpy(
            dtype=float
        )

        kappa = decaying_kappa(
            M,
            alpha,
            cr,
            ci,
        )

        p_left = P[:, 0]
        p_right = P[:, -1]

        # Right boundary:
        # p_y + kappa p = 0
        r_right = (
            py_right
            + kappa * p_right
        )

        # Left boundary:
        # p_y - kappa p = 0
        r_left = (
            py_left
            - kappa * p_left
        )

        scale_right = (
            np.abs(
                py_right
            )
            +
            np.abs(
                kappa
                * p_right
            )
            +
            EPS
        )

        scale_left = (
            np.abs(
                py_left
            )
            +
            np.abs(
                kappa
                * p_left
            )
            +
            EPS
        )

        for k, gid in enumerate(
            gids
        ):

            records.append(
                {
                    "global_index":
                        int(gid),

                    "branch":
                        str(
                            m.iloc[k][
                                "branch"
                            ]
                        ),

                    "Mach":
                        float(
                            M[k]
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

                    "kappa_real":
                        float(
                            kappa[k].real
                        ),

                    "kappa_imag":
                        float(
                            kappa[k].imag
                        ),

                    "abs_p_left":
                        float(
                            abs(
                                p_left[k]
                            )
                        ),

                    "abs_p_right":
                        float(
                            abs(
                                p_right[k]
                            )
                        ),

                    "abs_py_left":
                        float(
                            abs(
                                py_left[k]
                            )
                        ),

                    "abs_py_right":
                        float(
                            abs(
                                py_right[k]
                            )
                        ),

                    "robin_abs_left":
                        float(
                            abs(
                                r_left[k]
                            )
                        ),

                    "robin_abs_right":
                        float(
                            abs(
                                r_right[k]
                            )
                        ),

                    "robin_scaled_left":
                        float(
                            abs(
                                r_left[k]
                            )
                            /
                            scale_left[k]
                        ),

                    "robin_scaled_right":
                        float(
                            abs(
                                r_right[k]
                            )
                            /
                            scale_right[k]
                        ),
                }
            )

    df = pd.DataFrame(
        records
    )

    if len(df) != EXPECTED_N:

        raise RuntimeError(
            f"Loaded {len(df)} modes, "
            f"expected {EXPECTED_N}"
        )

    if df[
        "global_index"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate global_index"
        )

    finite_cols = [
        "kappa_real",
        "kappa_imag",
        "robin_abs_left",
        "robin_abs_right",
        "robin_scaled_left",
        "robin_scaled_right",
    ]

    if not np.isfinite(
        df[
            finite_cols
        ].to_numpy(
            dtype=float
        )
    ).all():

        raise RuntimeError(
            "Non-finite Robin audit value"
        )

    if (
        df[
            "kappa_real"
        ].min()
        < -1e-13
    ):

        raise RuntimeError(
            "Decay branch violation: "
            "negative Re(kappa)"
        )

    df.to_csv(
        OUTDIR
        / "C13C_POINTWISE_ROBIN.csv",
        index=False,
    )

    summary_rows = []

    for branch in [
        "A",
        "B",
    ]:

        for side in [
            "left",
            "right",
        ]:

            summary_rows.append(
                summarize(
                    df,
                    branch,
                    side,
                )
            )

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        OUTDIR
        / "C13C_SUMMARY.csv",
        index=False,
    )

    # Alpha-region audit.
    bins = [
        -np.inf,
        0.01,
        0.05,
        0.10,
        0.25,
        0.50,
        1.00,
        np.inf,
    ]

    labels = [
        "<=0.01",
        "0.01-0.05",
        "0.05-0.10",
        "0.10-0.25",
        "0.25-0.50",
        "0.50-1.00",
        ">1.00",
    ]

    df[
        "alpha_bin"
    ] = pd.cut(
        df["alpha"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    alpha_rows = []

    for (
        branch,
        alpha_bin,
    ), g in df.groupby(
        [
            "branch",
            "alpha_bin",
        ],
        observed=True,
    ):

        alpha_rows.append(
            {
                "branch":
                    branch,

                "alpha_bin":
                    str(
                        alpha_bin
                    ),

                "n":
                    int(
                        len(g)
                    ),

                "abs_right_p95":
                    float(
                        g[
                            "robin_abs_right"
                        ].quantile(
                            0.95
                        )
                    ),

                "abs_right_max":
                    float(
                        g[
                            "robin_abs_right"
                        ].max()
                    ),

                "scaled_right_p95":
                    float(
                        g[
                            "robin_scaled_right"
                        ].quantile(
                            0.95
                        )
                    ),

                "scaled_right_max":
                    float(
                        g[
                            "robin_scaled_right"
                        ].max()
                    ),
            }
        )

    alpha_summary = pd.DataFrame(
        alpha_rows
    )

    alpha_summary.to_csv(
        OUTDIR
        / "C13C_ALPHA_SUMMARY.csv",
        index=False,
    )

    # Worst points.
    worst = (
        df.sort_values(
            "robin_scaled_right",
            ascending=False,
        )
        .head(50)
        .copy()
    )

    worst.to_csv(
        OUTDIR
        / "C13C_WORST_RIGHT.csv",
        index=False,
    )

    status = {
        "stage":
            "C13c_classical_robin_audit",

        "status":
            "PASS",

        "n_modes":
            int(
                len(df)
            ),

        "n_A":
            int(
                (
                    df["branch"]
                    == "A"
                ).sum()
            ),

        "n_B":
            int(
                (
                    df["branch"]
                    == "B"
                ).sum()
            ),

        "y_min":
            float(
                y_reference[0]
            ),

        "y_max":
            float(
                y_reference[-1]
            ),

        "dy":
            float(
                y_reference[1]
                - y_reference[0]
            ),

        "derivative":
            (
                "fourth-order one-sided "
                "finite difference"
            ),

        "right_condition":
            (
                "p_y + kappa p = 0"
            ),

        "left_condition":
            (
                "p_y - kappa p = 0"
            ),

        "kappa":
            (
                "alpha sqrt(1-M^2 c^2), "
                "Re(kappa)>=0"
            ),

        "accuracy_threshold_selected":
            False,
    }

    (
        OUTDIR
        / "C13C_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print(
        "=" * 115
    )

    print(
        "C13c — CLASSICAL ROBIN AUDIT"
    )

    print(
        "=" * 115
    )

    print()

    print(
        summary.to_string(
            index=False
        )
    )

    print()

    print(
        "ALPHA REGIONS"
    )

    print(
        alpha_summary.to_string(
            index=False
        )
    )

    print()

    print(
        "WORST RIGHT-BOUNDARY POINTS"
    )

    print(
        worst[
            [
                "global_index",
                "branch",
                "Mach",
                "alpha",
                "cr",
                "ci",
                "abs_p_right",
                "kappa_real",
                "kappa_imag",
                "robin_abs_right",
                "robin_scaled_right",
            ]
        ]
        .head(20)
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
