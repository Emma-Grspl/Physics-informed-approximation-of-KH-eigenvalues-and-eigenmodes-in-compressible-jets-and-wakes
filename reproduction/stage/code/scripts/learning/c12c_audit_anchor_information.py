#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

NODE_FILE = (
    ROOT
    / "results/learning/anchor_design/"
    / "C12a/C12A_NODE_COMPLEXITY.csv"
)

ORDER_FILE = (
    ROOT
    / "results/learning/anchor_design/"
    / "C12b/C12B_ANCHOR_ORDER.csv"
)

MODAL_MANIFEST = (
    ROOT
    / "classical_ref/modal/C11/"
    / "C11_MODAL_SLICE_MANIFEST.csv"
)

MODAL_DIR = (
    ROOT
    / "classical_ref/modal/C11/slices"
)

OUTDIR = (
    ROOT
    / "results/learning/anchor_design/C12c"
)

BUDGETS = [
    16,
    24,
    32,
    48,
    64,
    96,
    128,
]

K_NEIGHBORS = 8
IDW_POWER = 2.0
EPS = 1e-12
CHUNK = 256

N_EXPECTED = 9212
N_Y_EXPECTED = 751


def as_bool(series):

    if series.dtype == bool:
        return series.to_numpy()

    return (
        series
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes",
            ]
        )
        .to_numpy()
    )


def load_modes(
    nodes,
):

    gid_to_row = {
        int(gid): i
        for i, gid
        in enumerate(
            nodes["global_index"]
        )
    }

    P = np.empty(
        (
            len(nodes),
            N_Y_EXPECTED,
        ),
        dtype=np.complex128,
    )

    loaded = np.zeros(
        len(nodes),
        dtype=bool,
    )

    manifest = pd.read_csv(
        MODAL_MANIFEST
    )

    y_reference = None

    for row in manifest.itertuples(
        index=False
    ):

        path = (
            MODAL_DIR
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

            gids = np.atleast_1d(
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

        if len(y) != N_Y_EXPECTED:

            raise RuntimeError(
                f"{path}: y-size "
                f"{len(y)} != "
                f"{N_Y_EXPECTED}"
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
                f"{path}: inconsistent y-grid"
            )

        if pr.ndim == 1:
            pr = pr[None, :]

        if pi.ndim == 1:
            pi = pi[None, :]

        if pr.shape != (
            len(gids),
            N_Y_EXPECTED,
        ):

            raise RuntimeError(
                f"{path}: bad p_real shape "
                f"{pr.shape}"
            )

        if pi.shape != pr.shape:

            raise RuntimeError(
                f"{path}: inconsistent "
                "real/imag shapes"
            )

        for k, gid in enumerate(
            gids
        ):

            gid = int(gid)

            if gid not in gid_to_row:

                raise RuntimeError(
                    f"gid {gid} absent "
                    "from C12a nodes"
                )

            i = gid_to_row[gid]

            if loaded[i]:

                raise RuntimeError(
                    f"duplicate modal gid={gid}"
                )

            P[i] = (
                pr[k]
                +
                1j * pi[k]
            )

            loaded[i] = True

    if not loaded.all():

        missing = nodes.loc[
            ~loaded,
            "global_index",
        ].tolist()

        raise RuntimeError(
            f"{len(missing)} modes missing"
        )

    return y_reference, P


def normalized_coordinates(
    frame,
):

    M = frame[
        "Mach"
    ].to_numpy(
        dtype=float
    )

    alpha = frame[
        "alpha"
    ].to_numpy(
        dtype=float
    )

    Mmin = M.min()
    Mmax = M.max()

    amin = alpha.min()
    amax = alpha.max()

    x = np.column_stack(
        [
            (M - Mmin)
            / (Mmax - Mmin),

            (alpha - amin)
            / (amax - amin),
        ]
    )

    return x


def build_knn_weights(
    query_coords,
    anchor_coords,
):

    diff = (
        query_coords[:, None, :]
        -
        anchor_coords[None, :, :]
    )

    D = np.sqrt(
        np.sum(
            diff * diff,
            axis=2,
        )
    )

    k = min(
        K_NEIGHBORS,
        anchor_coords.shape[0],
    )

    idx = np.argpartition(
        D,
        kth=k - 1,
        axis=1,
    )[:, :k]

    d = np.take_along_axis(
        D,
        idx,
        axis=1,
    )

    w = 1.0 / (
        d + EPS
    ) ** IDW_POWER

    w /= w.sum(
        axis=1,
        keepdims=True,
    )

    return idx, w


def pressure_metrics(
    predicted,
    reference,
):

    # Enforce the same amplitude convention as the
    # classical reference: max |p| = 1.
    scale = np.max(
        np.abs(predicted),
        axis=1,
    )

    scale = np.where(
        scale > 0.0,
        scale,
        1.0,
    )

    predicted = (
        predicted
        / scale[:, None]
    )

    inner = np.sum(
        np.conj(reference)
        * predicted,
        axis=1,
    )

    nr = np.linalg.norm(
        reference,
        axis=1,
    )

    npred = np.linalg.norm(
        predicted,
        axis=1,
    )

    overlap = (
        np.abs(inner)
        /
        (
            nr
            * npred
        )
    )

    overlap = np.clip(
        overlap,
        0.0,
        1.0,
    )

    phase = np.exp(
        -1j
        * np.angle(inner)
    )

    aligned = (
        predicted
        * phase[:, None]
    )

    rel_l2 = (
        np.linalg.norm(
            aligned
            - reference,
            axis=1,
        )
        /
        nr
    )

    return (
        overlap,
        rel_l2,
    )


def summarize_region(
    point_df,
    *,
    branch,
    budget,
    region,
    mask,
):

    g = point_df.loc[
        mask
    ]

    if len(g) == 0:
        return None

    return {
        "branch":
            branch,

        "budget":
            int(budget),

        "region":
            region,

        "n_eval":
            int(len(g)),

        "cr_mae":
            float(
                g[
                    "cr_abs_error"
                ].mean()
            ),

        "cr_p95_abs":
            float(
                g[
                    "cr_abs_error"
                ].quantile(0.95)
            ),

        "cr_max_abs":
            float(
                g[
                    "cr_abs_error"
                ].max()
            ),

        "ci_mae":
            float(
                g[
                    "ci_abs_error"
                ].mean()
            ),

        "ci_p95_abs":
            float(
                g[
                    "ci_abs_error"
                ].quantile(0.95)
            ),

        "ci_max_abs":
            float(
                g[
                    "ci_abs_error"
                ].max()
            ),

        "c_mae":
            float(
                g[
                    "c_abs_error"
                ].mean()
            ),

        "c_p95_abs":
            float(
                g[
                    "c_abs_error"
                ].quantile(0.95)
            ),

        "c_max_abs":
            float(
                g[
                    "c_abs_error"
                ].max()
            ),

        "p_rel_l2_mean":
            float(
                g[
                    "p_rel_l2"
                ].mean()
            ),

        "p_rel_l2_p95":
            float(
                g[
                    "p_rel_l2"
                ].quantile(0.95)
            ),

        "p_rel_l2_max":
            float(
                g[
                    "p_rel_l2"
                ].max()
            ),

        "overlap_mean":
            float(
                g[
                    "pressure_overlap"
                ].mean()
            ),

        "overlap_p05":
            float(
                g[
                    "pressure_overlap"
                ].quantile(0.05)
            ),

        "overlap_min":
            float(
                g[
                    "pressure_overlap"
                ].min()
            ),
    }


def evaluate_budget(
    *,
    branch,
    budget,
    branch_nodes,
    branch_P,
    anchor_order,
):

    coords = normalized_coordinates(
        branch_nodes
    )

    gids = branch_nodes[
        "global_index"
    ].to_numpy(
        dtype=int
    )

    gid_to_local = {
        int(gid): i
        for i, gid
        in enumerate(gids)
    }

    selected_gids = (
        anchor_order.loc[
            (
                anchor_order["branch"]
                == branch
            )
            &
            (
                anchor_order[
                    "anchor_order"
                ]
                <= budget
            ),
            "global_index",
        ]
        .astype(int)
        .tolist()
    )

    if len(selected_gids) != budget:

        raise RuntimeError(
            f"{branch}/{budget}: "
            f"{len(selected_gids)} anchors"
        )

    anchor_idx = np.array(
        [
            gid_to_local[g]
            for g in selected_gids
        ],
        dtype=int,
    )

    anchor_mask = np.zeros(
        len(branch_nodes),
        dtype=bool,
    )

    anchor_mask[
        anchor_idx
    ] = True

    eval_idx = np.flatnonzero(
        ~anchor_mask
    )

    anchor_coords = coords[
        anchor_idx
    ]

    eval_coords = coords[
        eval_idx
    ]

    knn_idx, weights = (
        build_knn_weights(
            eval_coords,
            anchor_coords,
        )
    )

    cr_anchor = branch_nodes[
        "cr_final"
    ].to_numpy(
        dtype=float
    )[anchor_idx]

    ci_anchor = branch_nodes[
        "ci_final"
    ].to_numpy(
        dtype=float
    )[anchor_idx]

    cr_pred = np.sum(
        weights
        * cr_anchor[
            knn_idx
        ],
        axis=1,
    )

    ci_pred = np.sum(
        weights
        * ci_anchor[
            knn_idx
        ],
        axis=1,
    )

    cr_ref = branch_nodes[
        "cr_final"
    ].to_numpy(
        dtype=float
    )[eval_idx]

    ci_ref = branch_nodes[
        "ci_final"
    ].to_numpy(
        dtype=float
    )[eval_idx]

    cr_err = np.abs(
        cr_pred
        - cr_ref
    )

    ci_err = np.abs(
        ci_pred
        - ci_ref
    )

    c_err = np.hypot(
        cr_err,
        ci_err,
    )

    P_anchor = branch_P[
        anchor_idx
    ]

    P_ref = branch_P[
        eval_idx
    ]

    p_rel_l2 = np.empty(
        len(eval_idx),
        dtype=float,
    )

    overlap = np.empty(
        len(eval_idx),
        dtype=float,
    )

    for start in range(
        0,
        len(eval_idx),
        CHUNK,
    ):

        stop = min(
            start + CHUNK,
            len(eval_idx),
        )

        jj = knn_idx[
            start:stop
        ]

        ww = weights[
            start:stop
        ]

        pred = np.einsum(
            "nk,nky->ny",
            ww,
            P_anchor[jj],
            optimize=True,
        )

        ov, e = pressure_metrics(
            pred,
            P_ref[
                start:stop
            ],
        )

        overlap[
            start:stop
        ] = ov

        p_rel_l2[
            start:stop
        ] = e

    eval_nodes = (
        branch_nodes
        .iloc[eval_idx]
        .copy()
        .reset_index(drop=True)
    )

    out = pd.DataFrame(
        {
            "branch":
                branch,

            "budget":
                int(budget),

            "global_index":
                eval_nodes[
                    "global_index"
                ].astype(int),

            "Mach":
                eval_nodes[
                    "Mach"
                ].astype(float),

            "alpha":
                eval_nodes[
                    "alpha"
                ].astype(float),

            "cr_ref":
                cr_ref,

            "cr_pred":
                cr_pred,

            "cr_abs_error":
                cr_err,

            "ci_ref":
                ci_ref,

            "ci_pred":
                ci_pred,

            "ci_abs_error":
                ci_err,

            "c_abs_error":
                c_err,

            "pressure_overlap":
                overlap,

            "p_rel_l2":
                p_rel_l2,

            "complexity_score":
                eval_nodes[
                    "diagnostic_complexity_score"
                ].astype(float),

            "near_sonic":
                as_bool(
                    eval_nodes[
                        "near_sonic"
                    ]
                ),

            "low_alpha":
                as_bool(
                    eval_nodes[
                        "low_alpha"
                    ]
                ),

            "support_boundary":
                as_bool(
                    eval_nodes[
                        "support_boundary"
                    ]
                ),
        }
    )

    out[
        "subsonic"
    ] = (
        out["Mach"]
        < 1.0 - 1e-12
    )

    out[
        "sonic"
    ] = np.isclose(
        out["Mach"],
        1.0,
        atol=1e-12,
        rtol=0.0,
    )

    out[
        "supersonic"
    ] = (
        out["Mach"]
        > 1.0 + 1e-12
    )

    threshold = branch_nodes[
        "diagnostic_complexity_score"
    ].quantile(
        0.95
    )

    out[
        "top5_complexity"
    ] = (
        out[
            "complexity_score"
        ]
        >= threshold
    )

    return out


def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    nodes = pd.read_csv(
        NODE_FILE,
        low_memory=False,
    )

    order = pd.read_csv(
        ORDER_FILE,
        low_memory=False,
    )

    if len(nodes) != N_EXPECTED:

        raise RuntimeError(
            f"Expected {N_EXPECTED} nodes, "
            f"got {len(nodes)}"
        )

    y, P = load_modes(
        nodes
    )

    point_results = []
    summaries = []

    for branch in [
        "A",
        "B",
    ]:

        global_rows = np.flatnonzero(
            nodes[
                "branch"
            ].astype(str).to_numpy()
            == branch
        )

        branch_nodes = (
            nodes
            .iloc[global_rows]
            .copy()
            .reset_index(drop=True)
        )

        branch_P = P[
            global_rows
        ]

        for budget in BUDGETS:

            print(
                f"[{branch}] "
                f"budget={budget}"
            )

            result = evaluate_budget(
                branch=branch,
                budget=budget,
                branch_nodes=branch_nodes,
                branch_P=branch_P,
                anchor_order=order,
            )

            point_results.append(
                result
            )

            regions = {
                "all":
                    np.ones(
                        len(result),
                        dtype=bool,
                    ),

                "top5_complexity":
                    result[
                        "top5_complexity"
                    ].to_numpy(),

                "support_boundary":
                    result[
                        "support_boundary"
                    ].to_numpy(),

                "near_sonic":
                    result[
                        "near_sonic"
                    ].to_numpy(),

                "low_alpha":
                    result[
                        "low_alpha"
                    ].to_numpy(),

                "subsonic":
                    result[
                        "subsonic"
                    ].to_numpy(),

                "sonic":
                    result[
                        "sonic"
                    ].to_numpy(),

                "supersonic":
                    result[
                        "supersonic"
                    ].to_numpy(),
            }

            for region, mask in (
                regions.items()
            ):

                row = summarize_region(
                    result,
                    branch=branch,
                    budget=budget,
                    region=region,
                    mask=mask,
                )

                if row is not None:
                    summaries.append(
                        row
                    )

    point_df = pd.concat(
        point_results,
        ignore_index=True,
    )

    summary = pd.DataFrame(
        summaries
    )

    point_df.to_csv(
        OUTDIR
        / "C12C_POINTWISE_ERRORS.csv",
        index=False,
    )

    summary.to_csv(
        OUTDIR
        / "C12C_SUMMARY.csv",
        index=False,
    )

    primary = (
        summary[
            summary["region"]
            == "all"
        ]
        .copy()
        .sort_values(
            [
                "branch",
                "budget",
            ]
        )
    )

    primary.to_csv(
        OUTDIR
        / "C12C_PRIMARY_BUDGET_CURVE.csv",
        index=False,
    )

    status = {
        "stage":
            "C12c_anchor_information_audit",

        "status":
            "PASS",

        "n_reference_points":
            int(len(nodes)),

        "n_y":
            int(len(y)),

        "budgets":
            BUDGETS,

        "interpolation":
            (
                f"{K_NEIGHBORS}-NN "
                f"IDW power={IDW_POWER} "
                "in branch-normalized "
                "(Mach, alpha)"
            ),

        "pressure_metric":
            (
                "max-|p| normalized, "
                "phase-invariant relL2 "
                "and normalized overlap"
            ),

        "final_anchor_budget_selected":
            False,
    }

    (
        OUTDIR
        / "C12C_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print()
    print(
        "=" * 120
    )

    print(
        "C12c — GLOBAL INFORMATION "
        "SUFFICIENCY"
    )

    print(
        "=" * 120
    )

    cols = [
        "branch",
        "budget",
        "n_eval",
        "cr_mae",
        "cr_max_abs",
        "ci_mae",
        "ci_max_abs",
        "p_rel_l2_mean",
        "p_rel_l2_p95",
        "p_rel_l2_max",
        "overlap_p05",
        "overlap_min",
    ]

    print()
    print(
        primary[
            cols
        ].to_string(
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
