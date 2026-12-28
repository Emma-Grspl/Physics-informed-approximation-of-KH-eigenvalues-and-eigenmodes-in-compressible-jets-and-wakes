#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from code.models.global_kh_pinn import GlobalKHPINN


ROOT = Path(__file__).resolve().parents[3]

ANCHOR_DIR = (
    ROOT
    / "assets/anchors/C12d"
)

MODAL_DIR = (
    ROOT
    / "classical_ref/modal/C11/slices"
)

C12A_DIR = (
    ROOT
    / "results/learning/anchor_design/C12a"
)

C13F_DIR = (
    ROOT
    / "results/learning/global_pinn/C13f"
)

OUTDIR = (
    ROOT
    / "results/learning/global_pinn/C13g"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

SEED = 12345
STEPS = 10000
BUDGET = 16

DTYPE = torch.float64

PARAM_BATCH = 64

GAUGE_Y = 1.0

EXPECTED = {
    "A": 3793,
    "B": 5387,
}


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def as_bool(series):

    if pd.api.types.is_bool_dtype(
        series
    ):
        return series.fillna(False)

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
                "y",
            ]
        )
    )


def locate_c12a_pointwise():

    required_base = {
        "branch",
        "diagnostic_complexity_score",
        "near_sonic",
        "low_alpha",
        "support_boundary",
    }

    candidates = []

    for path in sorted(
        C12A_DIR.glob("*.csv")
    ):

        try:

            head = pd.read_csv(
                path,
                nrows=3,
                low_memory=False,
            )

        except Exception:
            continue

        cols = set(
            head.columns
        )

        has_gid = (
            "global_index" in cols
            or
            "gid" in cols
        )

        if (
            has_gid
            and
            required_base.issubset(
                cols
            )
        ):

            candidates.append(
                path
            )

    if not candidates:

        discovered = []

        for path in sorted(
            C12A_DIR.glob("*.csv")
        ):

            try:

                head = pd.read_csv(
                    path,
                    nrows=1,
                    low_memory=False,
                )

                discovered.append(
                    {
                        "file":
                            str(path),

                        "columns":
                            list(
                                head.columns
                            ),
                    }
                )

            except Exception:
                pass

        raise RuntimeError(
            "Could not locate C12a pointwise "
            "complexity table.\n"
            + json.dumps(
                discovered,
                indent=2,
            )
        )

    # Prefer a file whose name explicitly says pointwise/node.
    candidates = sorted(
        candidates,
        key=lambda p: (
            0
            if (
                "point" in p.name.lower()
                or
                "node" in p.name.lower()
            )
            else 1,
            p.name,
        ),
    )

    return candidates[0]


def load_regions():

    path = locate_c12a_pointwise()

    df = pd.read_csv(
        path,
        low_memory=False,
    )

    if (
        "global_index"
        not in df.columns
        and
        "gid"
        in df.columns
    ):

        df = df.rename(
            columns={
                "gid":
                    "global_index"
            }
        )

    cols = [
        "global_index",
        "branch",
        "diagnostic_complexity_score",
        "near_sonic",
        "low_alpha",
        "support_boundary",
    ]

    df = df[
        cols
    ].copy()

    df[
        "global_index"
    ] = df[
        "global_index"
    ].astype(int)

    for col in [
        "near_sonic",
        "low_alpha",
        "support_boundary",
    ]:

        df[col] = as_bool(
            df[col]
        )

    if df[
        "global_index"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate global_index "
            "in C12a pointwise table."
        )

    # Define top 5% complexity using the complete
    # C11 support of EACH branch, not only holdout.
    df[
        "top5_complexity"
    ] = False

    thresholds = {}

    for branch in [
        "A",
        "B",
    ]:

        mask = (
            df["branch"]
            == branch
        )

        threshold = float(
            df.loc[
                mask,
                "diagnostic_complexity_score",
            ].quantile(
                0.95
            )
        )

        thresholds[
            branch
        ] = threshold

        df.loc[
            mask,
            "top5_complexity",
        ] = (
            df.loc[
                mask,
                "diagnostic_complexity_score",
            ]
            >= threshold
        )

    return (
        path,
        df,
        thresholds,
    )


def checkpoint_path(
    branch,
):

    return (
        C13F_DIR
        / (
            f"{branch}_N016_"
            f"seed{SEED}_"
            f"steps{STEPS}"
        )
        / "checkpoint.pt"
    )


def load_model(
    branch,
    device,
):

    path = checkpoint_path(
        branch
    )

    if not path.exists():

        raise FileNotFoundError(
            path
        )

    ckpt = torch.load(
        path,
        map_location=device,
    )

    if ckpt[
        "branch"
    ] != branch:

        raise RuntimeError(
            f"Checkpoint branch mismatch: "
            f"{ckpt['branch']} != {branch}"
        )

    model = GlobalKHPINN(
        branch=branch,
        **ckpt["config"],
    ).to(
        device=device,
        dtype=DTYPE,
    )

    model.load_state_dict(
        ckpt["model"],
        strict=True,
    )

    model.eval()

    return (
        path,
        ckpt,
        model,
    )


def predict_spectrum(
    model,
    df,
    device,
):

    cr_all = []
    ci_all = []

    batch = 2048

    for start in range(
        0,
        len(df),
        batch,
    ):

        g = df.iloc[
            start:start + batch
        ]

        M = torch.as_tensor(
            g[
                "Mach"
            ].to_numpy()[:, None],
            dtype=DTYPE,
            device=device,
        )

        alpha = torch.as_tensor(
            g[
                "alpha"
            ].to_numpy()[:, None],
            dtype=DTYPE,
            device=device,
        )

        with torch.no_grad():

            cr, ci = (
                model.eigenvalue(
                    M,
                    alpha,
                )
            )

        cr_all.append(
            cr.cpu()
            .numpy()
            .reshape(-1)
        )

        ci_all.append(
            ci.cpu()
            .numpy()
            .reshape(-1)
        )

    return (
        np.concatenate(
            cr_all
        ),
        np.concatenate(
            ci_all
        ),
    )


def modal_metrics(
    pred,
    ref,
):

    ref_norm = np.linalg.norm(
        ref,
        axis=1,
    )

    pred_norm = np.linalg.norm(
        pred,
        axis=1,
    )

    direct = (
        np.linalg.norm(
            pred - ref,
            axis=1,
        )
        /
        ref_norm
    )

    cross = np.sum(
        np.conj(ref)
        * pred,
        axis=1,
    )

    phase = np.angle(
        cross
    )

    aligned = (
        pred
        * np.exp(
            -1j
            * phase
        )[:, None]
    )

    phase_rel = (
        np.linalg.norm(
            aligned - ref,
            axis=1,
        )
        /
        ref_norm
    )

    overlap = (
        np.abs(
            cross
        )
        /
        (
            ref_norm
            * pred_norm
        )
    )

    return (
        direct,
        phase_rel,
        overlap,
    )


def evaluate_modal_branch(
    *,
    branch,
    model,
    df,
    device,
):

    records = []

    grouped = df.groupby(
        "modal_slice_file",
        sort=False,
    )

    n_slices = len(
        grouped
    )

    for islice, (
        slice_name,
        group,
    ) in enumerate(
        grouped,
        start=1,
    ):

        path = (
            MODAL_DIR
            / str(
                slice_name
            )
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

        if pr.ndim == 1:
            pr = pr[None, :]

        if pi.ndim == 1:
            pi = pi[None, :]

        if (
            len(y) != 751
        ):

            raise RuntimeError(
                f"{path}: "
                f"unexpected ny={len(y)}"
            )

        ig = int(
            np.argmin(
                np.abs(
                    y - GAUGE_Y
                )
            )
        )

        if abs(
            y[ig]
            - GAUGE_Y
        ) > 1e-12:

            raise RuntimeError(
                f"{path}: "
                "gauge y=1 absent."
            )

        group = (
            group.copy()
            .reset_index(
                drop=True
            )
        )

        rows = group[
            "modal_row_in_slice"
        ].to_numpy(
            dtype=int
        )

        expected_gids = group[
            "global_index"
        ].to_numpy(
            dtype=int
        )

        if np.any(
            rows < 0
        ) or np.any(
            rows >= len(gids)
        ):

            raise RuntimeError(
                f"{path}: invalid "
                "row_in_slice."
            )

        actual_gids = gids[
            rows
        ]

        if not np.array_equal(
            actual_gids,
            expected_gids,
        ):

            raise RuntimeError(
                f"{path}: modal row/global_index "
                "mismatch."
            )

        P_ref = (
            pr[
                rows,
                :,
            ]
            +
            1j
            * pi[
                rows,
                :,
            ]
        )

        # Convert frozen C11 normalization to the exact
        # PINN gauge p(1)=1.
        gauge = P_ref[
            :,
            ig,
        ]

        if np.min(
            np.abs(
                gauge
            )
        ) < 0.8:

            raise RuntimeError(
                f"{path}: unexpectedly "
                "small p(1)."
            )

        P_ref = (
            P_ref
            / gauge[:, None]
        )

        for start in range(
            0,
            len(group),
            PARAM_BATCH,
        ):

            stop = min(
                start
                + PARAM_BATCH,
                len(group),
            )

            sub = group.iloc[
                start:stop
            ].reset_index(
                drop=True
            )

            ref = P_ref[
                start:stop,
                :,
            ]

            nb = len(
                sub
            )

            M_np = sub[
                "Mach"
            ].to_numpy(
                dtype=float
            )

            alpha_np = sub[
                "alpha"
            ].to_numpy(
                dtype=float
            )

            M = torch.as_tensor(
                np.repeat(
                    M_np,
                    len(y),
                )[:, None],
                dtype=DTYPE,
                device=device,
            )

            alpha = torch.as_tensor(
                np.repeat(
                    alpha_np,
                    len(y),
                )[:, None],
                dtype=DTYPE,
                device=device,
            )

            yt = torch.as_tensor(
                np.tile(
                    y,
                    nb,
                )[:, None],
                dtype=DTYPE,
                device=device,
            )

            with torch.no_grad():

                pr_pred, pi_pred = (
                    model.mode(
                        M,
                        alpha,
                        yt,
                    )
                )

            pred = (
                pr_pred
                .reshape(
                    nb,
                    len(y),
                )
                .cpu()
                .numpy()
                +
                1j
                * pi_pred
                .reshape(
                    nb,
                    len(y),
                )
                .cpu()
                .numpy()
            )

            (
                direct,
                phase_rel,
                overlap,
            ) = modal_metrics(
                pred,
                ref,
            )

            gauge_error = np.abs(
                pred[
                    :,
                    ig,
                ]
                - 1.0
            )

            for k in range(
                nb
            ):

                records.append(
                    {
                        "global_index":
                            int(
                                sub.iloc[k][
                                    "global_index"
                                ]
                            ),

                        "p_gauge_rel_l2":
                            float(
                                direct[k]
                            ),

                        "p_rel_l2":
                            float(
                                phase_rel[k]
                            ),

                        "overlap":
                            float(
                                overlap[k]
                            ),

                        "gauge_abs_error":
                            float(
                                gauge_error[k]
                            ),
                    }
                )

        if (
            islice == 1
            or
            islice % 20 == 0
            or
            islice == n_slices
        ):

            print(
                f"{branch}: "
                f"modal slices "
                f"{islice}/{n_slices}",
                flush=True,
            )

    out = pd.DataFrame(
        records
    )

    if len(out) != len(df):

        raise RuntimeError(
            f"{branch}: modal audit "
            f"produced {len(out)} rows, "
            f"expected {len(df)}."
        )

    if out[
        "global_index"
    ].duplicated().any():

        raise RuntimeError(
            f"{branch}: duplicate "
            "modal global_index."
        )

    return out


def summarize(
    g,
):

    return {
        "n_eval":
            int(
                len(g)
            ),

        "cr_mae":
            float(
                g[
                    "cr_abs_error"
                ].mean()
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

        "ci_max_abs":
            float(
                g[
                    "ci_abs_error"
                ].max()
            ),

        "n_ci_negative":
            int(
                (
                    g[
                        "ci_pred"
                    ]
                    < 0.0
                ).sum()
            ),

        "p_gauge_rel_l2_mean":
            float(
                g[
                    "p_gauge_rel_l2"
                ].mean()
            ),

        "p_gauge_rel_l2_p95":
            float(
                g[
                    "p_gauge_rel_l2"
                ].quantile(
                    0.95
                )
            ),

        "p_gauge_rel_l2_max":
            float(
                g[
                    "p_gauge_rel_l2"
                ].max()
            ),

        "p_rel_l2_mean":
            float(
                g[
                    "p_rel_l2"
                ].mean()
            ),

        "p_rel_l2_p50":
            float(
                g[
                    "p_rel_l2"
                ].quantile(
                    0.50
                )
            ),

        "p_rel_l2_p95":
            float(
                g[
                    "p_rel_l2"
                ].quantile(
                    0.95
                )
            ),

        "p_rel_l2_p99":
            float(
                g[
                    "p_rel_l2"
                ].quantile(
                    0.99
                )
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
                    "overlap"
                ].mean()
            ),

        "overlap_p05":
            float(
                g[
                    "overlap"
                ].quantile(
                    0.05
                )
            ),

        "overlap_p01":
            float(
                g[
                    "overlap"
                ].quantile(
                    0.01
                )
            ),

        "overlap_min":
            float(
                g[
                    "overlap"
                ].min()
            ),

        "max_gauge_abs_error":
            float(
                g[
                    "gauge_abs_error"
                ].max()
            ),
    }


def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "DEVICE:",
        device,
    )

    (
        c12a_path,
        regions,
        complexity_thresholds,
    ) = load_regions()

    print(
        "C12a regions:",
        c12a_path,
    )

    print(
        "complexity thresholds:",
        complexity_thresholds,
    )

    all_pointwise = []
    checkpoint_hashes = {}

    for branch in [
        "A",
        "B",
    ]:

        print()
        print(
            "=" * 110
        )

        print(
            "BRANCH",
            branch,
        )

        print(
            "=" * 110
        )

        eval_path = (
            ANCHOR_DIR
            / (
                f"C12D_EVAL_"
                f"{branch}_N016.csv"
            )
        )

        df = pd.read_csv(
            eval_path,
            low_memory=False,
        )

        if len(df) != EXPECTED[
            branch
        ]:

            raise RuntimeError(
                f"{branch}: "
                f"n_eval={len(df)}, "
                f"expected="
                f"{EXPECTED[branch]}"
            )

        (
            ckpt_path,
            ckpt,
            model,
        ) = load_model(
            branch,
            device,
        )

        checkpoint_hashes[
            branch
        ] = sha256(
            ckpt_path
        )

        print(
            "checkpoint:",
            ckpt_path,
        )

        # ---------------------------------------------
        # Regional metadata
        # ---------------------------------------------

        r = regions[
            regions["branch"]
            == branch
        ].copy()

        df = df.merge(
            r,
            on=[
                "global_index",
                "branch",
            ],
            how="left",
            validate="one_to_one",
        )

        if df[
            "diagnostic_complexity_score"
        ].isna().any():

            bad = df[
                df[
                    "diagnostic_complexity_score"
                ].isna()
            ][
                "global_index"
            ].tolist()

            raise RuntimeError(
                f"{branch}: missing "
                f"C12a metadata for "
                f"{len(bad)} points."
            )

        for col in [
            "near_sonic",
            "low_alpha",
            "support_boundary",
            "top5_complexity",
        ]:

            df[col] = as_bool(
                df[col]
            )

        df[
            "supersonic"
        ] = (
            df["Mach"]
            > 1.0
        )

        # ---------------------------------------------
        # Spectrum
        # ---------------------------------------------

        (
            cr_pred,
            ci_pred,
        ) = predict_spectrum(
            model,
            df,
            device,
        )

        df[
            "cr_pred"
        ] = cr_pred

        df[
            "ci_pred"
        ] = ci_pred

        df[
            "cr_abs_error"
        ] = np.abs(
            cr_pred
            - df[
                "cr_ref"
            ].to_numpy(
                dtype=float
            )
        )

        df[
            "ci_abs_error"
        ] = np.abs(
            ci_pred
            - df[
                "ci_ref"
            ].to_numpy(
                dtype=float
            )
        )

        # ---------------------------------------------
        # Full modal holdout
        # ---------------------------------------------

        modal = evaluate_modal_branch(
            branch=branch,
            model=model,
            df=df,
            device=device,
        )

        df = df.merge(
            modal,
            on="global_index",
            how="left",
            validate="one_to_one",
        )

        metric_cols = [
            "p_gauge_rel_l2",
            "p_rel_l2",
            "overlap",
            "gauge_abs_error",
        ]

        if not np.isfinite(
            df[
                metric_cols
            ].to_numpy(
                dtype=float
            )
        ).all():

            raise RuntimeError(
                f"{branch}: "
                "nonfinite modal metric."
            )

        all_pointwise.append(
            df
        )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pointwise = pd.concat(
        all_pointwise,
        ignore_index=True,
    )

    pointwise.to_csv(
        OUTDIR
        / "C13G_POINTWISE.csv",
        index=False,
    )

    # =================================================
    # Global summary
    # =================================================

    global_rows = []

    for branch in [
        "A",
        "B",
    ]:

        g = pointwise[
            pointwise[
                "branch"
            ]
            == branch
        ]

        row = {
            "branch":
                branch,
        }

        row.update(
            summarize(g)
        )

        global_rows.append(
            row
        )

    global_summary = pd.DataFrame(
        global_rows
    )

    global_summary.to_csv(
        OUTDIR
        / "C13G_SUMMARY.csv",
        index=False,
    )

    # =================================================
    # Regional audit
    # =================================================

    regions_to_audit = [
        "all",
        "low_alpha",
        "near_sonic",
        "supersonic",
        "support_boundary",
        "top5_complexity",
    ]

    regional_rows = []

    for branch in [
        "A",
        "B",
    ]:

        gb = pointwise[
            pointwise[
                "branch"
            ]
            == branch
        ]

        for region in (
            regions_to_audit
        ):

            if region == "all":

                g = gb

            else:

                g = gb[
                    gb[
                        region
                    ]
                ]

            if len(g) == 0:
                continue

            row = {
                "branch":
                    branch,

                "region":
                    region,
            }

            row.update(
                summarize(g)
            )

            regional_rows.append(
                row
            )

    regional = pd.DataFrame(
        regional_rows
    )

    regional.to_csv(
        OUTDIR
        / "C13G_REGION_SUMMARY.csv",
        index=False,
    )

    # =================================================
    # Worst modal cases
    # =================================================

    worst = (
        pointwise
        .sort_values(
            [
                "p_rel_l2",
                "overlap",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .groupby(
            "branch",
            group_keys=False,
        )
        .head(50)
        .copy()
    )

    worst.to_csv(
        OUTDIR
        / "C13G_WORST_MODAL.csv",
        index=False,
    )

    status = {
        "stage":
            "C13g_full_modal_holdout_audit",

        "status":
            "PASS",

        "models":
            {
                "A":
                    (
                        "C13f/A_N016_"
                        "seed12345_steps10000"
                    ),

                "B":
                    (
                        "C13f/B_N016_"
                        "seed12345_steps10000"
                    ),
            },

        "anchor_budget":
            16,

        "evaluation":
            {
                "A":
                    EXPECTED["A"],

                "B":
                    EXPECTED["B"],

                "total":
                    (
                        EXPECTED["A"]
                        + EXPECTED["B"]
                    ),
            },

        "modal_reference":
            (
                "C11 full pressure mode, "
                "renormalized to p(y=1)=1"
            ),

        "primary_modal_metric":
            (
                "phase-invariant relative L2"
            ),

        "secondary_modal_metrics":
            [
                "normalized overlap",
                "direct gauge-fixed relative L2",
            ],

        "regional_audits":
            regions_to_audit,

        "c12a_region_source":
            str(
                c12a_path.relative_to(
                    ROOT
                )
            ),

        "complexity_q95_thresholds":
            complexity_thresholds,

        "checkpoint_sha256":
            checkpoint_hashes,

        "performance_threshold_selected":
            False,

        "anchor_budget_sufficiency_selected":
            False,
    }

    (
        OUTDIR
        / "C13G_STATUS.json"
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
        "C13g — GLOBAL HOLDOUT SUMMARY"
    )

    print(
        "=" * 120
    )

    print()

    print(
        global_summary.to_string(
            index=False
        )
    )

    print()

    print(
        "=" * 120
    )

    print(
        "C13g — REGIONAL MODAL AUDIT"
    )

    print(
        "=" * 120
    )

    print()

    cols = [
        "branch",
        "region",
        "n_eval",
        "cr_mae",
        "ci_mae",
        "p_rel_l2_mean",
        "p_rel_l2_p95",
        "p_rel_l2_max",
        "overlap_p05",
        "overlap_min",
    ]

    print(
        regional[
            cols
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "=" * 120
    )

    print(
        "WORST MODAL CASES"
    )

    print(
        "=" * 120
    )

    worst_cols = [
        "global_index",
        "branch",
        "Mach",
        "alpha",
        "cr_abs_error",
        "ci_abs_error",
        "p_rel_l2",
        "p_gauge_rel_l2",
        "overlap",
        "low_alpha",
        "near_sonic",
        "supersonic",
        "support_boundary",
        "top5_complexity",
    ]

    print(
        worst[
            worst_cols
        ]
        .groupby(
            "branch",
            group_keys=False,
        )
        .head(15)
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
