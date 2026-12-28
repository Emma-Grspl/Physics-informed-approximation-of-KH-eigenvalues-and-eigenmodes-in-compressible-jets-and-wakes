#!/usr/bin/env python3

from pathlib import Path
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from code.models.global_kh_pinn import (
    GlobalKHPINN,
    multiplied_pressure_residual,
    asymptotic_robin_residual,
)

from code.models.global_kh_pinn_A_corefactor_spectral_v1 import (
    GlobalKHPINNACoreFactorSpectralV1,
)


ROOT = Path(__file__).resolve().parents[3]

SPECTRUM = (
    ROOT
    / "classical_ref/spectral/C11/"
    / "reference_jet_all_full.csv"
)

MODAL_DIR = (
    ROOT
    / "classical_ref/modal/C11/slices"
)

ANCHOR_DIR = (
    ROOT
    / "assets/anchors/C12d"
)

WEIGHTS_FILE = (
    ROOT
    / "assets/configs/global_pinn/"
    / "C13D_PILOT_WEIGHTS.json"
)

OUTROOT = (
    ROOT
    / f"results/learning/global_pinn/C31_V30_A42_REPEATABILITY_V1/rep{int(os.environ['C31_V30_REP']):02d}/C30F0_modehead_v1_train"
)

DTYPE = torch.float64

Y_EXTENT = 15.0
GAUGE_Y = 1.0

N_PHYS = 512
N_CENTRAL = 384
N_OUTER = 128

LOG_EVERY = 100

CONFIGS = {
    "A": {
        "M_min": 0.0,
        "M_max": 1.9,
        "alpha_min": 0.001,
        "alpha_max": 1.998,
    },
    "B": {
        "M_min": 0.0,
        "M_max": 1.493,
        "alpha_min": 0.001,
        "alpha_max": 0.999,
    },
}


def T(x, device):
    return torch.as_tensor(
        x,
        dtype=DTYPE,
        device=device,
    )


def load_anchors(branch, budget):

    p = (
        ANCHOR_DIR
        / f"C12D_ANCHORS_{branch}_N{budget:03d}.csv"
    )

    a = pd.read_csv(
        p,
        low_memory=False,
    )

    modes = []
    yref = None

    for row in a.itertuples(
        index=False
    ):

        path = (
            MODAL_DIR
            / str(row.modal_slice_file)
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

        if pr.ndim == 1:
            pr = pr[None, :]

        if pi.ndim == 1:
            pi = pi[None, :]

        if yref is None:
            yref = y.copy()

        matches = np.flatnonzero(
            gids
            == int(row.global_index)
        )

        if len(matches) != 1:
            raise RuntimeError(
                f"gid {row.global_index}: "
                f"{len(matches)} matches"
            )

        k = int(matches[0])

        modes.append(
            pr[k]
            + 1j * pi[k]
        )

    P = np.asarray(
        modes,
        dtype=np.complex128,
    )

    ig = int(
        np.argmin(
            np.abs(
                yref - GAUGE_Y
            )
        )
    )

    P = (
        P
        / P[:, ig][:, None]
    )

    positive = (
        yref >= 0.0
    )

    return (
        a,
        yref[positive],
        P[:, positive],
    )


def modal_loss(
    model,
    M_anchor,
    alpha_anchor,
    yref,
    Pref,
    modal_indices,
    device,
):

    y = yref[
        modal_indices
    ]

    P = Pref[
        :,
        modal_indices,
    ]

    na = len(Pref)
    ny = len(y)

    M = (
        M_anchor
        .repeat_interleave(
            ny,
            dim=0,
        )
    )

    alpha = (
        alpha_anchor
        .repeat_interleave(
            ny,
            dim=0,
        )
    )

    yt = T(
        np.tile(
            y,
            na,
        )[:, None],
        device,
    )

    out = model(
        M,
        alpha,
        yt,
    )

    pr = (
        out["pr"]
        .reshape(
            na,
            ny,
        )
    )

    pi = (
        out["pi"]
        .reshape(
            na,
            ny,
        )
    )

    rr = T(
        P.real,
        device,
    )

    ri = T(
        P.imag,
        device,
    )

    num = torch.sum(
        (
            pr - rr
        ) ** 2
        +
        (
            pi - ri
        ) ** 2,
        dim=1,
    )

    den = torch.sum(
        rr * rr
        + ri * ri,
        dim=1,
    )

    return torch.mean(
        num / den
    )


def full_anchor_mode_metrics(
    model,
    M_anchor,
    alpha_anchor,
    yref,
    Pref,
    device,
):

    na = len(Pref)
    ny = len(yref)

    M = (
        M_anchor
        .repeat_interleave(
            ny,
            dim=0,
        )
    )

    alpha = (
        alpha_anchor
        .repeat_interleave(
            ny,
            dim=0,
        )
    )

    y = T(
        np.tile(
            yref,
            na,
        )[:, None],
        device,
    )

    with torch.no_grad():

        out = model(
            M,
            alpha,
            y,
        )

        pred = (
            out["pr"]
            .reshape(
                na,
                ny,
            )
            .cpu()
            .numpy()
            +
            1j
            * out["pi"]
            .reshape(
                na,
                ny,
            )
            .cpu()
            .numpy()
        )

    num = np.linalg.norm(
        pred - Pref,
        axis=1,
    )

    den = np.linalg.norm(
        Pref,
        axis=1,
    )

    err = num / den

    overlap = (
        np.abs(
            np.sum(
                np.conj(Pref)
                * pred,
                axis=1,
            )
        )
        /
        (
            np.linalg.norm(
                Pref,
                axis=1,
            )
            *
            np.linalg.norm(
                pred,
                axis=1,
            )
        )
    )

    return {
        "p_rel_l2_mean":
            float(
                np.mean(err)
            ),

        "p_rel_l2_max":
            float(
                np.max(err)
            ),

        "overlap_mean":
            float(
                np.mean(overlap)
            ),

        "overlap_min":
            float(
                np.min(overlap)
            ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--branch",
        choices=[
            "A",
            "B",
        ],
        required=True,
    )

    parser.add_argument(
        "--budget",
        type=int,
        choices=[
            
            16,
            20,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            29,
            30,
            31,
            32,
            48,
            64,
            96,
            128,
        ],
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

    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
    )

    parser.add_argument(
        "--relative-weight",
        type=float,
        required=True,
        choices=(0.01, 0.05, 0.20),
    )
    args = parser.parse_args()

    if (
        args.branch != "A"
        or args.budget != 30
        or args.seed != 12345
        or abs(args.core_scale - 1.0) > 1e-12
        or abs(args.relative_weight - 0.20) > 1e-12
        or args.steps not in (2, 2000)
    ):
        raise ValueError(
            "C30-F0 requires A, N30, seed12345, "
            "core_scale=1, wrel=0.20, steps=2 or 2000"
        )

    branch = args.branch
    seed = args.seed

    core_tag = (
        f"{args.core_scale:g}"
        .replace(".", "p")
    )

    run_name = (
        f"{branch}_N{args.budget:03d}_"
        f"seed{seed}_steps{args.steps}_"
        f"core-{core_tag}"
    )

    # C27: fixed experiment and collision-safe run naming.
    if args.branch != "A" or args.budget != 30:
        raise RuntimeError("C27 requires branch A and budget 30")

    if abs(args.core_scale - 1.0) > 1e-12:
        raise RuntimeError("C27 requires core_scale=1.0")

    run_name = (
        f"A_N030_seed{args.seed}_steps{args.steps}"
        f"_wrel{round(args.relative_weight*1000):04d}"
        f"_f0mode"
    )

    outdir = (
        OUTROOT
        / run_name
    )

    if outdir.exists() and any(outdir.iterdir()):
        raise RuntimeError(
            f"Refusing to overwrite existing C27 run: {outdir}"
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

    torch.manual_seed(
        seed
    )

    np.random.seed(
        seed
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )

    rng = np.random.default_rng(
        seed
    )

    with open(
        WEIGHTS_FILE
    ) as f:
        all_weights = json.load(f)

    weights = all_weights[
        branch
    ]

    spectrum = pd.read_csv(
        SPECTRUM,
        low_memory=False,
    )

    support = (
        spectrum[
            spectrum["branch"]
            == branch
        ][
            [
                "Mach",
                "alpha",
            ]
        ]
        .reset_index(
            drop=True
        )
    )

    (
        anchors,
        yref,
        Pref,
    ) = load_anchors(
        branch,
        args.budget,
    )

    M_anchor = T(
        anchors[
            "Mach"
        ].to_numpy()[:, None],
        device,
    )

    alpha_anchor = T(
        anchors[
            "alpha"
        ].to_numpy()[:, None],
        device,
    )

    cr_ref = T(
        anchors[
            "cr_ref"
        ].to_numpy()[:, None],
        device,
    )

    ci_ref = T(
        anchors[
            "ci_ref"
        ].to_numpy()[:, None],
        device,
    )

    # Fixed 128-point modal subsample,
    # evenly covering y in [0,15].
    modal_indices = np.unique(
        np.linspace(
            0,
            len(yref) - 1,
            128,
        ).round().astype(int)
    )

    if branch != "A":
        raise ValueError(
            "C14h is an A-branch diagnostic."
        )

    model = GlobalKHPINNACoreFactorSpectralV1(
        branch=branch,
        core_scale=args.core_scale,
        **CONFIGS[branch],
    ).to(
        device=device,
        dtype=DTYPE,
    )

    # C30-F0: strict parent checkpoint initialization.
    import hashlib

    parent_path = (
        ROOT
        / "results/learning/global_pinn"
        / f"C31_V30_A42_REPEATABILITY_V1/rep{int(os.environ['C31_V30_REP']):02d}/C28S_relative_v1_train"
        / "A_N030_seed12345_steps10000_wrel0200"
        / "checkpoint.pt"
    )

    parent_sha256 = hashlib.sha256(
        parent_path.read_bytes()
    ).hexdigest()

    parent = torch.load(
        parent_path,
        map_location="cpu",
    )

    if (
        parent.get("model_class")
        != "GlobalKHPINNACoreFactorSpectralV1"
        or parent.get("branch") != "A"
        or parent.get("seed") != 12345
        or parent.get("steps") != 10000
    ):
        raise RuntimeError("Unexpected parent checkpoint metadata")

    model.load_state_dict(parent["model"], strict=True)

    for p in model.encoder.parameters():
        p.requires_grad_(False)

    for p in model.spectral_head.parameters():
        p.requires_grad_(False)

    for p in model.mode_head.parameters():
        p.requires_grad_(True)

    frozen_snapshot = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
        if name.startswith(("encoder.", "spectral_head."))
    }

    n_trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    if n_trainable != 93282:
        raise RuntimeError(
            f"Unexpected trainable parameters: {n_trainable}"
        )

    print(
        "C30-F0 parent SHA256:", parent_sha256,
        "trainable:", n_trainable,
        flush=True,
    )

    optimizer = torch.optim.Adam(
        model.mode_head.parameters(),
        lr=1e-4,
    )

    history = []

    numerical_failure = None

    for step in range(
        1,
        args.steps + 1,
    ):

        # -------------------------------------------------
        # Fixed learning-rate schedule for convergence pilot
        # -------------------------------------------------

        if step <= 2000:
            current_lr = 1e-3

        elif step <= 5000:
            current_lr = 3e-4

        elif step <= 8000:
            current_lr = 1e-4

        else:
            current_lr = 3e-5

        # Reduced fine-tuning LR; never above 1e-4.
        current_lr = min(current_lr, 1e-4)

        for group in optimizer.param_groups:
            group["lr"] = current_lr

        ids = rng.integers(
            0,
            len(support),
            size=N_PHYS,
        )

        sampled = support.iloc[
            ids
        ]

        y_c = rng.uniform(
            0.0,
            4.0,
            size=N_CENTRAL,
        )

        y_o = rng.uniform(
            4.0,
            Y_EXTENT,
            size=N_OUTER,
        )

        y_np = np.concatenate(
            [
                y_c,
                y_o,
            ]
        )

        rng.shuffle(
            y_np
        )

        M = T(
            sampled[
                "Mach"
            ].to_numpy()[:, None],
            device,
        )

        alpha = T(
            sampled[
                "alpha"
            ].to_numpy()[:, None],
            device,
        )

        y = T(
            y_np[:, None],
            device,
        )

        y.requires_grad_(
            True
        )

        out = model(
            M,
            alpha,
            y,
        )

        rr, ri = (
            multiplied_pressure_residual(
                M=M,
                alpha=alpha,
                y=y,
                cr=out["cr"],
                ci=out["ci"],
                pr=out["pr"],
                pi=out["pi"],
            )
        )

        Lpde = torch.mean(
            rr * rr
            + ri * ri
        )

        yL = torch.full(
            (
                N_PHYS,
                1,
            ),
            Y_EXTENT,
            dtype=DTYPE,
            device=device,
            requires_grad=True,
        )

        outL = model(
            M,
            alpha,
            yL,
        )

        br, bi = (
            asymptotic_robin_residual(
                M=M,
                alpha=alpha,
                y=yL,
                cr=outL["cr"],
                ci=outL["ci"],
                pr=outL["pr"],
                pi=outL["pi"],
            )
        )

        Lrobin = torch.mean(
            br * br
            + bi * bi
        )

        cr, ci = model.eigenvalue(
            M_anchor,
            alpha_anchor,
        )

        Lcr = torch.mean(
            (
                cr - cr_ref
            ) ** 2
        )

        Lci = torch.mean(
            (
                ci - ci_ref
            ) ** 2
        )

        # C28-S: relative spectral loss, anchors only.
        Lrelative = torch.mean(
            (
                (cr - cr_ref).square()
                + (ci - ci_ref).square()
            )
            / (
                cr_ref.square()
                + ci_ref.square()
                + 1e-6
            )
        )

        Lmode = modal_loss(
            model,
            M_anchor,
            alpha_anchor,
            yref,
            Pref,
            modal_indices,
            device,
        )

        _, ci_phys = (
            model.eigenvalue(
                M,
                alpha,
            )
        )

        Lneg = torch.mean(
            torch.relu(
                -ci_phys
            ) ** 2
        )

        losses = {
            "pde":
                Lpde,

            "robin":
                Lrobin,

            "cr_anchor":
                Lcr,

            "ci_anchor":
                Lci,

            "mode_anchor":
                Lmode,

            "ci_negative":
                Lneg,
        }

        total = sum(
            float(
                weights[name]
            )
            * value
            for name, value
            in losses.items()
        )

        total = total + args.relative_weight * Lrelative

        optimizer.zero_grad(
            set_to_none=True
        )

        total.backward()

        grad_sq = 0.0

        gradients_finite = True

        for p in model.parameters():

            if p.grad is None:
                continue

            if not torch.isfinite(
                p.grad
            ).all():

                gradients_finite = False
                break

            grad_sq += float(
                torch.sum(
                    p.grad.detach()
                    * p.grad.detach()
                ).cpu()
            )

        if (
            not torch.isfinite(
                total
            )
            or
            not gradients_finite
        ):

            numerical_failure = (
                f"nonfinite at "
                f"step={step}"
            )

            break

        grad_norm = (
            grad_sq ** 0.5
        )

        optimizer.step()

        if (
            step == 1
            or
            step % LOG_EVERY == 0
            or
            step == args.steps
        ):

            row = {
                "step":
                    step,

                "lr":
                    current_lr,

                "total":
                    float(
                        total.detach().cpu()
                    ),

                "gradient_norm":
                    grad_norm,
            }

            for name, loss in (
                losses.items()
            ):

                row[name] = float(
                    loss.detach().cpu()
                )

            history.append(
                row
            )

            print(
                f"{branch} "
                f"step={step:5d} | "
                f"lr={current_lr:.1e} | "
                f"total={row['total']:.6e} | "
                f"PDE={row['pde']:.3e} | "
                f"R={row['robin']:.3e} | "
                f"cr={row['cr_anchor']:.3e} | "
                f"ci={row['ci_anchor']:.3e} | "
                f"mode={row['mode_anchor']:.3e} | "
                f"neg={row['ci_negative']:.3e} | "
                f"|g|={grad_norm:.3e}",
                flush=True,
            )

    pd.DataFrame(
        history
    ).to_csv(
        outdir
        / "history.csv",
        index=False,
    )

    # =====================================================
    # Final anchor metrics
    # =====================================================

    with torch.no_grad():

        cr_pred, ci_pred = (
            model.eigenvalue(
                M_anchor,
                alpha_anchor,
            )
        )

    cr_pred = (
        cr_pred.cpu()
        .numpy()
        .reshape(-1)
    )

    ci_pred = (
        ci_pred.cpu()
        .numpy()
        .reshape(-1)
    )

    anchor_metrics = {
        "cr_mae":
            float(
                np.mean(
                    np.abs(
                        cr_pred
                        - anchors[
                            "cr_ref"
                        ].to_numpy()
                    )
                )
            ),

        "ci_mae":
            float(
                np.mean(
                    np.abs(
                        ci_pred
                        - anchors[
                            "ci_ref"
                        ].to_numpy()
                    )
                )
            ),
    }

    anchor_metrics.update(
        full_anchor_mode_metrics(
            model,
            M_anchor,
            alpha_anchor,
            yref,
            Pref,
            device,
        )
    )

    # =====================================================
    # Spectral holdout metrics over ALL non-anchor C11 pts
    # =====================================================

    eval_df = pd.read_csv(
        ANCHOR_DIR
        / (
            f"C12D_EVAL_{branch}_"
            f"N{args.budget:03d}.csv"
        ),
        low_memory=False,
    )

    M_eval = T(
        eval_df[
            "Mach"
        ].to_numpy()[:, None],
        device,
    )

    alpha_eval = T(
        eval_df[
            "alpha"
        ].to_numpy()[:, None],
        device,
    )

    with torch.no_grad():

        cr_e, ci_e = (
            model.eigenvalue(
                M_eval,
                alpha_eval,
            )
        )

    cr_e = (
        cr_e.cpu()
        .numpy()
        .reshape(-1)
    )

    ci_e = (
        ci_e.cpu()
        .numpy()
        .reshape(-1)
    )

    cr_true = eval_df[
        "cr_ref"
    ].to_numpy()

    ci_true = eval_df[
        "ci_ref"
    ].to_numpy()

    holdout_spectral = {
        "n_eval":
            int(
                len(eval_df)
            ),

        "cr_mae":
            float(
                np.mean(
                    np.abs(
                        cr_e - cr_true
                    )
                )
            ),

        "cr_max_abs":
            float(
                np.max(
                    np.abs(
                        cr_e - cr_true
                    )
                )
            ),

        "ci_mae":
            float(
                np.mean(
                    np.abs(
                        ci_e - ci_true
                    )
                )
            ),

        "ci_max_abs":
            float(
                np.max(
                    np.abs(
                        ci_e - ci_true
                    )
                )
            ),

        "n_ci_negative":
            int(
                np.sum(
                    ci_e < 0.0
                )
            ),

        "fraction_ci_negative":
            float(
                np.mean(
                    ci_e < 0.0
                )
            ),

        "ci_pred_min":
            float(
                np.min(
                    ci_e
                )
            ),

        "ci_pred_p01":
            float(
                np.quantile(
                    ci_e,
                    0.01,
                )
            ),

        "ci_pred_p05":
            float(
                np.quantile(
                    ci_e,
                    0.05,
                )
            ),

        "mean_abs_negative_ci":
            float(
                np.mean(
                    np.abs(
                        ci_e[
                            ci_e < 0.0
                        ]
                    )
                )
                if np.any(
                    ci_e < 0.0
                )
                else 0.0
            ),

        "true_ci_min":
            float(
                np.min(
                    ci_true
                )
            ),

        "true_ci_p01":
            float(
                np.quantile(
                    ci_true,
                    0.01,
                )
            ),
    }

    status = {
        "c30_experiment": "F0_mode_head_only",
        "parent_checkpoint": str(
            parent_path.relative_to(ROOT)
        ),
        "parent_checkpoint_sha256": parent_sha256,
        "trainable_module": "mode_head",
        "frozen_modules": ["encoder", "spectral_head"],
        "trainable_parameters": n_trainable,
        "new_modal_anchors": 0,
        "c28_relative_weight": float(args.relative_weight),
        "c28_relative_loss": "complex_relative_mse_anchors",
        "stage":
            "C30F0_A_modehead_finetune_v1",

        "status":
            (
                "PASS"
                if numerical_failure is None
                else "FAIL"
            ),

        "branch":
            branch,

        "anchor_budget":
            int(
                args.budget
            ),

        "modal_ansatz":
            "bounded_core_factor",

        "core_scale":
            float(
                args.core_scale
            ),

        "mode_anchor_weight":
            float(
                weights[
                    "mode_anchor"
                ]
            ),

        "seed":
            seed,

        "requested_steps":
            args.steps,

        "completed_steps":
            (
                history[-1]["step"]
                if history
                else 0
            ),

        "device":
            str(
                device
            ),

        "dtype":
            str(
                DTYPE
            ),

        "learning_rate_schedule":
            {
                "1-2000":
                    1e-3,

                "2001-5000":
                    3e-4,

                "5001-8000":
                    1e-4,

                "8001-10000":
                    3e-5,
            },

        "weights":
            weights,

        "numerical_failure":
            numerical_failure,

        "anchor_metrics":
            anchor_metrics,

        "holdout_spectral_metrics":
            holdout_spectral,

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

    # Assert exact frozen-parameter invariance.
    final_state = model.state_dict()

    for name, before in frozen_snapshot.items():
        after = final_state[name].detach().cpu()
        if not torch.equal(before, after):
            raise RuntimeError(
                f"Frozen parameter changed: {name}"
            )

    if hashlib.sha256(
        parent_path.read_bytes()
    ).hexdigest() != parent_sha256:
        raise RuntimeError("Parent checkpoint changed")

    print("C30-F0 FROZEN PARAMETERS: EXACT MATCH", flush=True)

    torch.save(
        {
            "model":
                model.state_dict(),

            "branch":
                branch,

            "budget":
                int(
                    args.budget
                ),

            "model_class":
                "GlobalKHPINNACoreFactorSpectralV1",

            "modal_ansatz":
                "bounded_core_factor",

            "core_scale":
                float(
                    args.core_scale
                ),

            "seed":
                seed,

            "steps":
                args.steps,

            "weights":
                weights,

            "config":
                CONFIGS[
                    branch
                ],
        },
        outdir
        / "checkpoint.pt",
    )

    print()
    print(
        json.dumps(
            status,
            indent=2,
        )
    )

    if numerical_failure is not None:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
