#!/usr/bin/env python3

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from code.models.global_kh_pinn_A_corefactor_spectral_v1 import (
    GlobalKHPINNACoreFactorSpectralV1,
)
from code.scripts.learning.c27a_train_A_spectral_v1 import CONFIGS


R = Path("results/learning/global_pinn")
TRAIN = R / "C29W_modalweight_v1_train"
OUT = R / "C29W_modalweight_v1_spectral_audit"

BASELINE = R / "C16_v5_full_domain_results"
ANCHORS = Path(
    "assets/anchors/C12d/C12D_ANCHORS_A_N030.csv"
)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def evaluate(model, data, device):
    cr_parts = []
    ci_parts = []

    with torch.no_grad():
        for start in range(0, len(data), 256):
            z = data.iloc[start:start + 256]

            M = torch.as_tensor(
                z.Mach.to_numpy()[:, None],
                dtype=torch.float64,
                device=device,
            )
            a = torch.as_tensor(
                z.alpha.to_numpy()[:, None],
                dtype=torch.float64,
                device=device,
            )

            cr, ci = model.eigenvalue(M, a)

            assert cr.shape == M.shape
            assert ci.shape == M.shape

            cr_parts.append(
                cr.cpu().numpy().reshape(-1)
            )
            ci_parts.append(
                ci.cpu().numpy().reshape(-1)
            )

    return (
        np.concatenate(cr_parts),
        np.concatenate(ci_parts),
    )


def summarize(z):
    ec = z.spectral_rel_error.to_numpy()
    dcr = z.cr_pred.to_numpy() - z.cr_ref.to_numpy()
    dci = z.ci_pred.to_numpy() - z.ci_ref.to_numpy()

    return {
        "n": len(z),
        "spectral_mean": float(ec.mean()),
        "spectral_p95": float(np.quantile(ec, .95)),
        "spectral_p99": float(np.quantile(ec, .99)),
        "spectral_max": float(ec.max()),
        "cr_mae": float(np.abs(dcr).mean()),
        "ci_mae": float(np.abs(dci).mean()),
        "ci_bias": float(dci.mean()),
        "n_ci_negative": int((z.ci_pred < 0).sum()),
        "ci_min": float(z.ci_pred.min()),
        "n_spectral_gt_5pct": int((ec > .05).sum()),
        "worst_global_index": int(
            z.iloc[np.argmax(ec)].global_index
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--modal-weight",
        type=float,
        required=True,
        choices=(1.0, 2.0),
    )
    ap.add_argument(
        "--relative-weight",
        type=float,
        required=True,
        choices=(0.01, 0.05, 0.20),
    )
    args = ap.parse_args()

    if args.seed not in (12345, 23456, 34567):
        raise ValueError("Unexpected seed")

    run = (
        f"A_N030_seed{args.seed}_steps10000"
        f"_wrel{round(args.relative_weight*1000):04d}"
        f"_wmode{round(args.modal_weight*1000):04d}"
    )

    ckpath = TRAIN / run / "checkpoint.pt"
    # C16 reference is independent of C28 loss weight.
    baseline_run = f"A_N030_seed{args.seed}_steps10000"
    refpath = BASELINE / baseline_run / "pointwise.csv"

    if not ckpath.exists():
        raise FileNotFoundError(ckpath)

    source = pd.read_csv(refpath)
    assert len(source) == 3809
    assert source.global_index.is_unique

    required = [
        "global_index", "Mach", "alpha",
        "cr_ref", "ci_ref",
    ]

    assert np.isfinite(
        source[required[1:]].to_numpy(dtype=float)
    ).all()
    assert (source.alpha > 0).all()

    anchors = pd.read_csv(ANCHORS)
    ids = set(anchors.global_index.astype(int))

    assert len(ids) == 30
    assert ids.issubset(set(source.global_index))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        ckpath, map_location="cpu"
    )

    if checkpoint.get("model_class") != (
        "GlobalKHPINNACoreFactorSpectralV1"
    ):
        raise RuntimeError(
            "Checkpoint class does not match C27"
        )

    model = GlobalKHPINNACoreFactorSpectralV1(
        branch="A",
        core_scale=1.0,
        **CONFIGS["A"],
    ).to(device=device, dtype=torch.float64)

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )
    model.eval()

    cr, ci = evaluate(model, source, device)

    assert np.isfinite(cr).all()
    assert np.isfinite(ci).all()

    # Build a genuinely new pointwise table.
    keep = required + [
        col for col in (
            "low_alpha",
            "near_sonic",
            "supersonic",
            "support_boundary",
            "top5_complexity",
        )
        if col in source.columns
    ]

    result = source[keep].copy()
    result["cr_pred"] = cr
    result["ci_pred"] = ci

    result["spectral_rel_error"] = (
        np.hypot(
            result.cr_pred - result.cr_ref,
            result.ci_pred - result.ci_ref,
        ) / np.maximum(
            np.hypot(result.cr_ref, result.ci_ref),
            1e-15,
        )
    )

    holdout = result.loc[
        ~result.global_index.isin(ids)
    ].copy()

    assert len(holdout) == 3779

    full_metrics = summarize(result)
    holdout_metrics = summarize(holdout)

    # Published thresholds are separate from program success.
    spectral_pass = bool(
        holdout_metrics["spectral_mean"] < .02
        and holdout_metrics["spectral_max"] < .05
    )

    summary = {
        "c28_relative_weight": args.relative_weight,
        "status": "AUDIT_COMPLETED",
        "branch": "A",
        "seed": args.seed,
        "checkpoint": str(ckpath),
        "checkpoint_sha256": sha(ckpath),
        "reference": str(refpath),
        "reference_sha256": sha(refpath),
        "full": full_metrics,
        "holdout": holdout_metrics,
        "spectral_pass": spectral_pass,
        "modal_audit_status": "NOT_YET_PERFORMED",
    }

    dest = OUT / run

    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError(
            f"Audit destination already populated: {dest}"
        )

    dest.mkdir(parents=True, exist_ok=True)

    result.to_csv(dest / "pointwise.csv", index=False)
    (dest / "status.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print(json.dumps(summary, indent=2))
    print("\nC27 SPECTRAL AUDIT: COMPLETE")


if __name__ == "__main__":
    main()
