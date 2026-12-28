#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

SPECTRUM = (
    ROOT
    / "results/classical/global_v1/"
    / "augmented_reference/"
    / "C11E_spectrum_all.csv"
)

OLD_MANIFEST = (
    ROOT
    / "assets/manifests/classical_global_v1/"
    / "C11_MODAL_SLICE_MANIFEST.csv"
)

OLD_DIR = (
    ROOT
    / "results/classical/global_v1/"
    / "modal_production/slices"
)

NEW_MANIFEST = (
    ROOT
    / "assets/manifests/classical_global_v1/"
    / "C11F_RECOVERED_MODAL_SLICE_MANIFEST.csv"
)

NEW_DIR = (
    ROOT
    / "results/classical/global_v1/"
    / "modal_recovery/slices"
)

OUTDIR = (
    ROOT
    / "results/classical/global_v1/"
    / "modal_augmented/analysis"
)

N_EXPECTED = 9212
N_OLD_EXPECTED = 8750
N_NEW_EXPECTED = 462
N_Y = 751

PARITY_TOL = 1e-10
CENTER_TOL = 1e-10
PHASE_TOL = 1e-10
NORM_TOL = 1e-10
SPECTRUM_TOL = 1e-13

# Only alpha-neighbour pairs with a genuine local spacing
# are used in the local continuity decision.
LOCAL_ALPHA_MAX = 0.0500000001

OVERLAP_REVIEW = 0.95
OVERLAP_STRICT_REVIEW = 0.90


def pressure_metrics(p1, p2):

    n1 = np.linalg.norm(p1)
    n2 = np.linalg.norm(p2)

    if n1 == 0.0 or n2 == 0.0:
        return 0.0, np.inf

    inner = np.vdot(p1, p2)

    overlap = float(
        abs(inner)
        / (n1 * n2)
    )

    overlap = min(
        1.0,
        max(0.0, overlap),
    )

    # If p2 = exp(i phi) p1:
    # <p1,p2> = exp(i phi)||p1||^2.
    rotation = np.exp(
        -1j * np.angle(inner)
    )

    aligned = p2 * rotation

    rel_l2 = float(
        np.linalg.norm(
            aligned - p1
        )
        / n1
    )

    return overlap, rel_l2


def broadcast_numeric_array(
    x,
    n,
    name,
):

    arr = np.asarray(
        x,
        dtype=float,
    )

    # Historical C11a slices may store metadata such as
    # Mach as a scalar because one NPZ corresponds to one
    # fixed (branch, Mach) slice.
    if arr.ndim == 0:

        return np.full(
            n,
            float(arr),
            dtype=float,
        )

    arr = arr.reshape(-1)

    if len(arr) == 1 and n > 1:

        return np.full(
            n,
            float(arr[0]),
            dtype=float,
        )

    if len(arr) != n:

        raise RuntimeError(
            f"{name}: metadata length "
            f"{len(arr)} != number of modes {n}"
        )

    return arr


def decode_branch_array(
    x,
    n,
):

    arr = np.asarray(x)

    if arr.ndim == 0:

        arr = np.full(
            n,
            arr.item(),
            dtype=object,
        )

    else:

        arr = arr.reshape(-1)

        if len(arr) == 1 and n > 1:

            arr = np.full(
                n,
                arr[0],
                dtype=object,
            )

        elif len(arr) != n:

            raise RuntimeError(
                "branch metadata length "
                f"{len(arr)} != number "
                f"of modes {n}"
            )

    out = []

    for value in arr:

        if isinstance(
            value,
            bytes,
        ):
            value = value.decode()

        out.append(
            str(value)
        )

    return np.asarray(
        out,
        dtype=str,
    )

def load_collection(
    *,
    manifest_file,
    directory,
    spec_by_gid,
    modes,
    diagnostics,
    source_name,
):

    manifest = pd.read_csv(
        manifest_file
    )

    y_reference = None

    for row in manifest.itertuples(
        index=False
    ):

        path = (
            directory
            / str(row.slice_file)
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Missing modal slice: {path}"
            )

        with np.load(
            path,
            allow_pickle=False,
        ) as z:

            required = {
                "y",
                "global_index",
                "branch",
                "Mach",
                "alpha",
                "cr",
                "ci",
                "p_real",
                "p_imag",
                "canonical_parity_error",
                "center_condition_error",
                "phase_anchor_imag_abs",
                "phase_anchor_real",
                "max_abs_p",
            }

            missing_keys = (
                required
                - set(z.files)
            )

            if missing_keys:
                raise RuntimeError(
                    f"{path}: missing NPZ keys "
                    f"{sorted(missing_keys)}"
                )

            y = np.asarray(
                z["y"],
                dtype=float,
            )

            gids = np.atleast_1d(
                np.asarray(
                    z["global_index"],
                    dtype=int,
                )
            ).reshape(-1)

            n = len(gids)

            branches = decode_branch_array(
                z["branch"],
                n,
            )

            Mach = broadcast_numeric_array(
                z["Mach"],
                n,
                "Mach",
            )

            alpha = broadcast_numeric_array(
                z["alpha"],
                n,
                "alpha",
            )

            cr = broadcast_numeric_array(
                z["cr"],
                n,
                "cr",
            )

            ci = broadcast_numeric_array(
                z["ci"],
                n,
                "ci",
            )

            p_real = np.asarray(
                z["p_real"],
                dtype=float,
            )

            p_imag = np.asarray(
                z["p_imag"],
                dtype=float,
            )

            # Also support a hypothetical single-mode slice.
            if p_real.ndim == 1:
                p_real = p_real[None, :]

            if p_imag.ndim == 1:
                p_imag = p_imag[None, :]

            P = (
                p_real
                +
                1j * p_imag
            )

            parity = broadcast_numeric_array(
                z[
                    "canonical_parity_error"
                ],
                n,
                "canonical_parity_error",
            )

            center = broadcast_numeric_array(
                z[
                    "center_condition_error"
                ],
                n,
                "center_condition_error",
            )

            phase_imag = broadcast_numeric_array(
                z[
                    "phase_anchor_imag_abs"
                ],
                n,
                "phase_anchor_imag_abs",
            )

            phase_real = broadcast_numeric_array(
                z[
                    "phase_anchor_real"
                ],
                n,
                "phase_anchor_real",
            )

            max_abs = broadcast_numeric_array(
                z["max_abs_p"],
                n,
                "max_abs_p",
            )

        if len(y) != N_Y:
            raise RuntimeError(
                f"{path}: expected {N_Y} y points, "
                f"got {len(y)}."
            )

        if y_reference is None:
            y_reference = y.copy()

        elif not np.allclose(
            y,
            y_reference,
            rtol=0.0,
            atol=1e-14,
        ):
            raise RuntimeError(
                f"{path}: inconsistent y-grid."
            )

        n = len(gids)

        if P.shape != (n, N_Y):
            raise RuntimeError(
                f"{path}: P shape={P.shape}, "
                f"expected {(n, N_Y)}."
            )

        for array_name, array in [
            ("branch", branches),
            ("Mach", Mach),
            ("alpha", alpha),
            ("cr", cr),
            ("ci", ci),
            ("parity", parity),
            ("center", center),
            ("phase_imag", phase_imag),
            ("phase_real", phase_real),
            ("max_abs", max_abs),
        ]:

            if len(array) != n:
                raise RuntimeError(
                    f"{path}: {array_name} length "
                    f"{len(array)} != {n}."
                )

        for k, gid in enumerate(gids):

            gid = int(gid)

            if gid in modes:
                raise RuntimeError(
                    f"Duplicate modal global_index={gid}."
                )

            if gid not in spec_by_gid.index:
                raise RuntimeError(
                    f"Modal global_index={gid} "
                    "absent from augmented spectrum."
                )

            s = spec_by_gid.loc[gid]

            branch_delta = (
                str(branches[k])
                != str(s["branch"])
            )

            dMach = abs(
                float(Mach[k])
                - float(s["Mach"])
            )

            dalpha = abs(
                float(alpha[k])
                - float(s["alpha"])
            )

            dcr = abs(
                float(cr[k])
                - float(s["cr_final"])
            )

            dci = abs(
                float(ci[k])
                - float(s["ci_final"])
            )

            spectrum_delta = max(
                dMach,
                dalpha,
                dcr,
                dci,
            )

            p = P[k]

            if not (
                np.isfinite(p.real).all()
                and
                np.isfinite(p.imag).all()
            ):
                raise RuntimeError(
                    f"Non-finite pressure at gid={gid}."
                )

            modes[gid] = p

            diagnostics.append(
                {
                    "global_index":
                        gid,

                    "source":
                        source_name,

                    "branch":
                        str(branches[k]),

                    "Mach":
                        float(Mach[k]),

                    "alpha":
                        float(alpha[k]),

                    "cr":
                        float(cr[k]),

                    "ci":
                        float(ci[k]),

                    "branch_mismatch":
                        bool(branch_delta),

                    "spectrum_delta":
                        float(
                            spectrum_delta
                        ),

                    "canonical_parity_error":
                        float(parity[k]),

                    "center_condition_error":
                        float(center[k]),

                    "phase_anchor_imag_abs":
                        float(
                            phase_imag[k]
                        ),

                    "phase_anchor_real":
                        float(
                            phase_real[k]
                        ),

                    "normalization_error":
                        float(
                            abs(
                                max_abs[k]
                                - 1.0
                            )
                        ),
                }
            )

    return manifest


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    spec = pd.read_csv(
        SPECTRUM
    )

    if len(spec) != N_EXPECTED:
        raise RuntimeError(
            f"Expected {N_EXPECTED} spectral points, "
            f"got {len(spec)}."
        )

    if spec[
        "global_index"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate spectral global_index."
        )

    if spec.duplicated(
        subset=[
            "branch",
            "Mach",
            "alpha",
        ]
    ).any():
        raise RuntimeError(
            "Duplicate spectral coordinates."
        )

    spec_by_gid = (
        spec
        .set_index("global_index")
        .sort_index()
    )

    recovered_ids = set(
        spec.loc[
            spec[
                "C10_validation_class"
            ].astype(str)
            == "C11d_C1_recovered",
            "global_index",
        ].astype(int)
    )

    if len(recovered_ids) != N_NEW_EXPECTED:
        raise RuntimeError(
            f"Expected {N_NEW_EXPECTED} recovered IDs, "
            f"got {len(recovered_ids)}."
        )

    modes = {}
    diagnostics = []

    old_manifest = load_collection(
        manifest_file=OLD_MANIFEST,
        directory=OLD_DIR,
        spec_by_gid=spec_by_gid,
        modes=modes,
        diagnostics=diagnostics,
        source_name="C11a_original",
    )

    new_manifest = load_collection(
        manifest_file=NEW_MANIFEST,
        directory=NEW_DIR,
        spec_by_gid=spec_by_gid,
        modes=modes,
        diagnostics=diagnostics,
        source_name="C11f_recovered",
    )

    diag = pd.DataFrame(
        diagnostics
    )

    actual_ids = set(
        modes.keys()
    )

    expected_ids = set(
        spec["global_index"].astype(int)
    )

    missing_ids = sorted(
        expected_ids - actual_ids
    )

    extra_ids = sorted(
        actual_ids - expected_ids
    )

    source_counts = (
        diag["source"]
        .value_counts()
        .to_dict()
    )

    hard_failures = []

    if len(modes) != N_EXPECTED:
        hard_failures.append(
            f"loaded modes={len(modes)}, "
            f"expected={N_EXPECTED}"
        )

    if source_counts.get(
        "C11a_original",
        0,
    ) != N_OLD_EXPECTED:

        hard_failures.append(
            "wrong number of original C11a modes"
        )

    if source_counts.get(
        "C11f_recovered",
        0,
    ) != N_NEW_EXPECTED:

        hard_failures.append(
            "wrong number of recovered C11f modes"
        )

    if missing_ids:
        hard_failures.append(
            f"{len(missing_ids)} missing global IDs"
        )

    if extra_ids:
        hard_failures.append(
            f"{len(extra_ids)} extra global IDs"
        )

    if diag[
        "branch_mismatch"
    ].any():

        hard_failures.append(
            "branch metadata mismatch"
        )

    max_spectrum_delta = float(
        diag[
            "spectrum_delta"
        ].max()
    )

    if max_spectrum_delta > SPECTRUM_TOL:
        hard_failures.append(
            f"spectrum metadata delta "
            f"{max_spectrum_delta:.3e} "
            f"> {SPECTRUM_TOL:.1e}"
        )

    max_parity = float(
        diag[
            "canonical_parity_error"
        ].max()
    )

    max_center = float(
        diag[
            "center_condition_error"
        ].max()
    )

    max_phase = float(
        diag[
            "phase_anchor_imag_abs"
        ].max()
    )

    max_norm = float(
        diag[
            "normalization_error"
        ].max()
    )

    if max_parity > PARITY_TOL:
        hard_failures.append(
            "canonical parity tolerance failed"
        )

    if max_center > CENTER_TOL:
        hard_failures.append(
            "center-condition tolerance failed"
        )

    if max_phase > PHASE_TOL:
        hard_failures.append(
            "phase-anchor imaginary tolerance failed"
        )

    if max_norm > NORM_TOL:
        hard_failures.append(
            "pressure normalization tolerance failed"
        )

    if (
        diag[
            "phase_anchor_real"
        ]
        <= 0.0
    ).any():

        hard_failures.append(
            "non-positive phase anchor"
        )

    diag.to_csv(
        OUTDIR
        / "C11G_MODE_DIAGNOSTICS.csv",
        index=False,
    )

    pairs = []
    gaps = []

    # ---------------------------------------------------------
    # alpha-continuity: fixed branch, fixed Mach
    # ---------------------------------------------------------

    for (
        branch,
        Mach,
    ), group in spec.groupby(
        [
            "branch",
            "Mach",
        ],
        sort=True,
    ):

        g = (
            group
            .sort_values("alpha")
            .reset_index(drop=True)
        )

        for i in range(
            len(g) - 1
        ):

            a = g.iloc[i]
            b = g.iloc[i + 1]

            delta = (
                float(b["alpha"])
                - float(a["alpha"])
            )

            gid1 = int(
                a["global_index"]
            )

            gid2 = int(
                b["global_index"]
            )

            if delta > LOCAL_ALPHA_MAX:

                gaps.append(
                    {
                        "branch":
                            branch,

                        "axis":
                            "alpha",

                        "global_index_1":
                            gid1,

                        "global_index_2":
                            gid2,

                        "Mach_1":
                            float(a["Mach"]),

                        "Mach_2":
                            float(b["Mach"]),

                        "alpha_1":
                            float(a["alpha"]),

                        "alpha_2":
                            float(b["alpha"]),

                        "delta_parameter":
                            delta,
                    }
                )

                continue

            overlap, rel_l2 = (
                pressure_metrics(
                    modes[gid1],
                    modes[gid2],
                )
            )

            pairs.append(
                {
                    "branch":
                        branch,

                    "axis":
                        "alpha",

                    "global_index_1":
                        gid1,

                    "global_index_2":
                        gid2,

                    "Mach_1":
                        float(a["Mach"]),

                    "Mach_2":
                        float(b["Mach"]),

                    "alpha_1":
                        float(a["alpha"]),

                    "alpha_2":
                        float(b["alpha"]),

                    "delta_parameter":
                        delta,

                    "pressure_overlap":
                        overlap,

                    "aligned_pressure_rel_l2":
                        rel_l2,

                    "involves_recovered":
                        (
                            gid1 in recovered_ids
                            or
                            gid2 in recovered_ids
                        ),

                    "cross_sonic":
                        False,
                }
            )

    # ---------------------------------------------------------
    # Mach-continuity: fixed branch, fixed alpha.
    #
    # Keep every consecutive Mach pair. Unlike the previous
    # false alpha=0.05 -> 0.65 comparison, these are actual
    # consecutive points on the resolved branch support.
    # ---------------------------------------------------------

    for (
        branch,
        alpha,
    ), group in spec.groupby(
        [
            "branch",
            "alpha",
        ],
        sort=True,
    ):

        g = (
            group
            .sort_values("Mach")
            .reset_index(drop=True)
        )

        for i in range(
            len(g) - 1
        ):

            a = g.iloc[i]
            b = g.iloc[i + 1]

            M1 = float(
                a["Mach"]
            )

            M2 = float(
                b["Mach"]
            )

            delta = M2 - M1

            gid1 = int(
                a["global_index"]
            )

            gid2 = int(
                b["global_index"]
            )

            overlap, rel_l2 = (
                pressure_metrics(
                    modes[gid1],
                    modes[gid2],
                )
            )

            touches_sonic = bool(
                (
                    M1 < 1.0 <= M2
                )
                or
                (
                    M1 <= 1.0 < M2
                )
            )

            pairs.append(
                {
                    "branch":
                        branch,

                    "axis":
                        "Mach",

                    "global_index_1":
                        gid1,

                    "global_index_2":
                        gid2,

                    "Mach_1":
                        M1,

                    "Mach_2":
                        M2,

                    "alpha_1":
                        float(a["alpha"]),

                    "alpha_2":
                        float(b["alpha"]),

                    "delta_parameter":
                        delta,

                    "pressure_overlap":
                        overlap,

                    "aligned_pressure_rel_l2":
                        rel_l2,

                    "involves_recovered":
                        (
                            gid1 in recovered_ids
                            or
                            gid2 in recovered_ids
                        ),

                    "cross_sonic":
                        touches_sonic,
                }
            )

    pair_df = pd.DataFrame(
        pairs
    )

    gap_df = pd.DataFrame(
        gaps
    )

    pair_df[
        "warning_flag"
    ] = (
        pair_df[
            "pressure_overlap"
        ]
        < OVERLAP_REVIEW
    )

    pair_df[
        "review_flag"
    ] = (
        pair_df[
            "pressure_overlap"
        ]
        < OVERLAP_STRICT_REVIEW
    )

    pair_df.to_csv(
        OUTDIR
        / "C11G_LOCAL_CONTINUITY_PAIRS.csv",
        index=False,
    )

    gap_df.to_csv(
        OUTDIR
        / "C11G_NONLOCAL_ALPHA_GAPS.csv",
        index=False,
    )

    summary = (
        pair_df
        .groupby(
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
                    x.quantile(0.01),
            ),

            p05_overlap=(
                "pressure_overlap",
                lambda x:
                    x.quantile(0.05),
            ),

            median_overlap=(
                "pressure_overlap",
                "median",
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
        / "C11G_CONTINUITY_SUMMARY.csv",
        index=False,
    )

    recovered_pairs = (
        pair_df[
            pair_df[
                "involves_recovered"
            ]
        ]
        .sort_values(
            "pressure_overlap"
        )
    )

    recovered_pairs.to_csv(
        OUTDIR
        / "C11G_RECOVERED_CONTINUITY_PAIRS.csv",
        index=False,
    )

    sonic = (
        pair_df[
            pair_df[
                "cross_sonic"
            ]
        ]
        .sort_values(
            "pressure_overlap"
        )
    )

    sonic.to_csv(
        OUTDIR
        / "C11G_SONIC_CONTINUITY.csv",
        index=False,
    )

    warnings = (
        pair_df[
            pair_df[
                "warning_flag"
            ]
        ]
        .sort_values(
            "pressure_overlap"
        )
    )

    warnings.to_csv(
        OUTDIR
        / "C11G_WARNING_PAIRS.csv",
        index=False,
    )

    reviews = (
        pair_df[
            pair_df[
                "review_flag"
            ]
        ]
        .sort_values(
            "pressure_overlap"
        )
    )

    reviews.to_csv(
        OUTDIR
        / "C11G_REVIEW_PAIRS.csv",
        index=False,
    )

    # Hard failures dominate everything.
    if hard_failures:
        status = "FAIL"

    elif len(reviews):
        status = "REVIEW_REQUIRED"

    else:
        status = "PASS"

    result = {
        "stage":
            "C11g_augmented_modal_audit",

        "status":
            status,

        "n_spectral_points":
            int(len(spec)),

        "n_modes_loaded":
            int(len(modes)),

        "n_original_modes":
            int(
                source_counts.get(
                    "C11a_original",
                    0,
                )
            ),

        "n_recovered_modes":
            int(
                source_counts.get(
                    "C11f_recovered",
                    0,
                )
            ),

        "max_spectrum_delta":
            max_spectrum_delta,

        "max_canonical_parity_error":
            max_parity,

        "max_center_condition_error":
            max_center,

        "max_phase_anchor_imag":
            max_phase,

        "max_normalization_error":
            max_norm,

        "n_local_continuity_pairs":
            int(len(pair_df)),

        "min_global_local_overlap":
            float(
                pair_df[
                    "pressure_overlap"
                ].min()
            ),

        "n_overlap_below_0p95":
            int(len(warnings)),

        "n_overlap_below_0p90":
            int(len(reviews)),

        "n_pairs_involving_recovered":
            int(
                len(recovered_pairs)
            ),

        "min_overlap_involving_recovered":
            float(
                recovered_pairs[
                    "pressure_overlap"
                ].min()
            ),

        "n_sonic_pairs":
            int(len(sonic)),

        "min_sonic_overlap":
            (
                float(
                    sonic[
                        "pressure_overlap"
                    ].min()
                )
                if len(sonic)
                else None
            ),

        "n_nonlocal_alpha_gaps":
            int(
                len(gap_df)
            ),

        "hard_failures":
            hard_failures,
    }

    (
        OUTDIR
        / "C11G_STATUS.json"
    ).write_text(
        json.dumps(
            result,
            indent=2,
        )
        + "\n"
    )

    print("=" * 110)
    print(
        "C11g — AUGMENTED GLOBAL PRESSURE MODE AUDIT"
    )
    print("=" * 110)

    print()
    print(
        "spectrum:",
        len(spec),
    )

    print(
        "modes:",
        len(modes),
    )

    print(
        "old/new:",
        source_counts,
    )

    print()
    print("CONTINUITY SUMMARY")

    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        "pairs involving recovered points =",
        len(recovered_pairs),
    )

    print(
        "min recovered overlap =",
        recovered_pairs[
            "pressure_overlap"
        ].min(),
    )

    print()
    print(
        "nonlocal alpha gaps =",
        len(gap_df),
    )

    if len(gap_df):

        print(
            gap_df.head(30)
            .to_string(index=False)
        )

    print()
    print(
        json.dumps(
            result,
            indent=2,
        )
    )

    if hard_failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
