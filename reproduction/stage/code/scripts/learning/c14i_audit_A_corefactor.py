#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from code.models.global_kh_pinn import GlobalKHPINN

from code.models.global_kh_pinn_A_corefactor import (
    GlobalKHPINNACoreFactor,
)

from code.scripts.learning.c13g_audit_full_modal_holdout import (
    ANCHOR_DIR,
    as_bool,
    evaluate_modal_branch,
    load_regions,
    predict_spectrum,
    summarize,
)


ROOT = Path(__file__).resolve().parents[3]

TRAIN_ROOT = (
    ROOT
    / "results/learning/global_pinn/C14h"
)

OUTROOT = (
    ROOT
    / "results/learning/global_pinn/C14i"
)

DTYPE = torch.float64


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--branch",
        choices=["A", "B"],
        required=True,
    )

    parser.add_argument(
        "--budget",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--core-scale",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=10000,
    )

    args = parser.parse_args()

    branch = args.branch
    budget = args.budget
    seed = args.seed
    steps = args.steps

    core_tag = (
        f"{args.core_scale:g}"
        .replace(".", "p")
    )

    run_name = (
        f"{branch}_N{budget:03d}_"
        f"seed{seed}_steps{steps}_"
        f"core-{core_tag}"
    )

    train_dir = (
        TRAIN_ROOT
        / run_name
    )

    checkpoint = (
        train_dir
        / "checkpoint.pt"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(
            checkpoint
        )

    outdir = (
        OUTROOT
        / run_name
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "DEVICE:",
        device
    )

    print(
        "RUN:",
        run_name
    )

    ckpt = torch.load(
        checkpoint,
        map_location=device,
    )

    if ckpt["branch"] != branch:
        raise RuntimeError(
            "Checkpoint branch mismatch."
        )

    if branch != "A":
        raise ValueError(
            "C14i is an A-branch audit."
        )

    core_scale = float(
        ckpt.get(
            "core_scale",
            args.core_scale,
        )
    )

    if abs(
        core_scale
        - args.core_scale
    ) > 1e-12:
        raise RuntimeError(
            f"Requested core_scale="
            f"{args.core_scale}, "
            f"checkpoint has "
            f"{core_scale}."
        )

    model = GlobalKHPINNACoreFactor(
        branch=branch,
        core_scale=core_scale,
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

    eval_path = (
        ANCHOR_DIR
        / (
            f"C12D_EVAL_{branch}_"
            f"N{budget:03d}.csv"
        )
    )

    df = pd.read_csv(
        eval_path,
        low_memory=False,
    )

    (
        c12a_path,
        regions,
        complexity_thresholds,
    ) = load_regions()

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

        raise RuntimeError(
            "Missing C12a regional metadata."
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

    df["supersonic"] = (
        df["Mach"] > 1.0
    )

    # =====================================================
    # Spectral predictions
    # =====================================================

    (
        cr_pred,
        ci_pred,
    ) = predict_spectrum(
        model,
        df,
        device,
    )

    df["cr_pred"] = cr_pred
    df["ci_pred"] = ci_pred

    df["cr_abs_error"] = np.abs(
        cr_pred
        - df[
            "cr_ref"
        ].to_numpy(
            dtype=float
        )
    )

    df["ci_abs_error"] = np.abs(
        ci_pred
        - df[
            "ci_ref"
        ].to_numpy(
            dtype=float
        )
    )

    # =====================================================
    # Full pressure modes
    # =====================================================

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
            "Non-finite modal metric."
        )

    df.to_csv(
        outdir
        / "pointwise.csv",
        index=False,
    )

    # =====================================================
    # Global summary
    # =====================================================

    global_summary = {
        "branch":
            branch,

        "budget":
            budget,

        "core_scale":
            float(
                args.core_scale
            ),

        "seed":
            seed,
    }

    global_summary.update(
        summarize(df)
    )

    pd.DataFrame(
        [
            global_summary
        ]
    ).to_csv(
        outdir
        / "summary.csv",
        index=False,
    )

    # =====================================================
    # Regional summary
    # =====================================================

    region_names = [
        "all",
        "low_alpha",
        "near_sonic",
        "supersonic",
        "support_boundary",
        "top5_complexity",
    ]

    regional_rows = []

    for region in region_names:

        if region == "all":

            g = df

        else:

            g = df[
                df[region]
            ]

        if len(g) == 0:
            continue

        row = {
            "branch":
                branch,

            "budget":
                budget,

            "seed":
                seed,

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
        outdir
        / "region_summary.csv",
        index=False,
    )

    # =====================================================
    # Worst modal points
    # =====================================================

    worst = (
        df.sort_values(
            [
                "p_rel_l2",
                "overlap",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .head(50)
        .copy()
    )

    worst.to_csv(
        outdir
        / "worst_modal.csv",
        index=False,
    )

    status = {
        "stage":
            "C14i_A_corefactor_full_modal_holdout",

        "status":
            "PASS",

        "run":
            run_name,

        "branch":
            branch,

        "budget":
            budget,

        "seed":
            seed,

        "steps":
            steps,

        "n_eval":
            int(
                len(df)
            ),

        "checkpoint":
            str(
                checkpoint.relative_to(
                    ROOT
                )
            ),

        "checkpoint_sha256":
            sha256(
                checkpoint
            ),

        "modal_reference":
            (
                "C11 pressure mode "
                "renormalized to p(y=1)=1"
            ),

        "primary_modal_metric":
            (
                "phase-invariant relative L2"
            ),

        "c12a_region_source":
            str(
                c12a_path.relative_to(
                    ROOT
                )
            ),

        "complexity_q95_threshold":
            complexity_thresholds[
                branch
            ],

        "performance_threshold_selected":
            False,
    }

    (
        outdir
        / "status.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print()
    print("=" * 115)
    print("GLOBAL")
    print("=" * 115)

    print(
        pd.DataFrame(
            [
                global_summary
            ]
        ).to_string(
            index=False
        )
    )

    print()
    print("=" * 115)
    print("REGIONS")
    print("=" * 115)

    cols = [
        "branch",
        "budget",
        "seed",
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
        json.dumps(
            status,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
