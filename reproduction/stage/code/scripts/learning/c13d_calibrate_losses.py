#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from code.models.global_kh_pinn import (
    GlobalKHPINN,
    multiplied_pressure_residual,
    asymptotic_robin_residual,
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

OUTDIR = (
    ROOT
    / "results/learning/global_pinn/C13d"
)

SEEDS = [
    12345,
    23456,
    34567,
]

N_PHYS = 512

N_PHYS_CENTRAL = 384
N_PHYS_OUTER = (
    N_PHYS
    - N_PHYS_CENTRAL
)

Y_CENTRAL_MAX = 4.0
Y_EXTENT = 15.0

GAUGE_Y = 1.0

DTYPE = torch.float64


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


def tensor(
    x,
    device,
):

    return torch.as_tensor(
        x,
        dtype=DTYPE,
        device=device,
    )


def load_anchor_reference(
    branch,
):

    path = (
        ANCHOR_DIR
        / (
            f"C12D_ANCHORS_"
            f"{branch}_N016.csv"
        )
    )

    anchors = pd.read_csv(
        path,
        low_memory=False,
    )

    if len(anchors) != 16:

        raise RuntimeError(
            f"{branch}: expected 16 anchors, "
            f"got {len(anchors)}"
        )

    modes = []
    y_reference = None

    for row in anchors.itertuples(
        index=False
    ):

        slice_path = (
            MODAL_DIR
            / str(
                row.modal_slice_file
            )
        )

        if not slice_path.exists():

            raise FileNotFoundError(
                slice_path
            )

        with np.load(
            slice_path,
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

        if y_reference is None:

            y_reference = y.copy()

        elif not np.allclose(
            y,
            y_reference,
            atol=1e-14,
            rtol=0.0,
        ):

            raise RuntimeError(
                "Inconsistent modal y-grid"
            )

        matches = np.flatnonzero(
            gids
            == int(
                row.global_index
            )
        )

        if len(matches) != 1:

            raise RuntimeError(
                f"gid={row.global_index}: "
                f"{len(matches)} matches "
                f"in {slice_path}"
            )

        k = int(
            matches[0]
        )

        p = (
            pr[k]
            + 1j * pi[k]
        )

        modes.append(
            p
        )

    P = np.asarray(
        modes,
        dtype=np.complex128,
    )

    # ---------------------------------------------
    # Convert C11 max-|p| convention to the hard
    # network gauge p(y=1) = 1 exactly.
    # ---------------------------------------------

    ig = int(
        np.argmin(
            np.abs(
                y_reference
                - GAUGE_Y
            )
        )
    )

    if abs(
        y_reference[ig]
        - GAUGE_Y
    ) > 1e-12:

        raise RuntimeError(
            "Gauge y=1 absent "
            "from modal grid."
        )

    pg = P[:, ig]

    if np.min(
        np.abs(pg)
    ) < 0.8:

        raise RuntimeError(
            f"{branch}: unexpectedly "
            "small p(1)"
        )

    P = (
        P
        / pg[:, None]
    )

    # Exact parity means positive half is enough
    # for anchor supervision.
    positive = (
        y_reference >= 0.0
    )

    y_positive = (
        y_reference[
            positive
        ]
    )

    P_positive = (
        P[
            :,
            positive,
        ]
    )

    return (
        anchors,
        y_positive,
        P_positive,
    )


def sample_physics(
    *,
    support,
    seed,
):

    rng = np.random.default_rng(
        seed
    )

    if len(support) < N_PHYS:

        raise RuntimeError(
            "Not enough support points"
        )

    ids = rng.choice(
        len(support),
        size=N_PHYS,
        replace=False,
    )

    sampled = (
        support
        .iloc[ids]
        .reset_index(drop=True)
    )

    # Concentrate most y-collocation points where
    # U and U' are non-negligible, while preserving
    # a quarter of points in the far field.
    y_central = rng.uniform(
        0.0,
        Y_CENTRAL_MAX,
        size=N_PHYS_CENTRAL,
    )

    y_outer = rng.uniform(
        Y_CENTRAL_MAX,
        Y_EXTENT,
        size=N_PHYS_OUTER,
    )

    y = np.concatenate(
        [
            y_central,
            y_outer,
        ]
    )

    rng.shuffle(
        y
    )

    return (
        sampled,
        y,
    )


def build_losses(
    *,
    branch,
    model,
    support,
    anchors,
    y_anchor,
    P_anchor,
    seed,
    device,
):

    sampled, y_phys_np = (
        sample_physics(
            support=support,
            seed=seed,
        )
    )

    # =====================================================
    # Physics collocation
    #
    # IMPORTANT:
    # only Mach/alpha coordinates are used here.
    # No non-anchor c or p values enter training/calibration.
    # =====================================================

    M_phys = tensor(
        sampled[
            "Mach"
        ].to_numpy()[:, None],
        device,
    )

    alpha_phys = tensor(
        sampled[
            "alpha"
        ].to_numpy()[:, None],
        device,
    )

    y_phys = tensor(
        y_phys_np[:, None],
        device,
    )

    y_phys.requires_grad_(
        True
    )

    out = model(
        M_phys,
        alpha_phys,
        y_phys,
    )

    rr, ri = (
        multiplied_pressure_residual(
            M=M_phys,
            alpha=alpha_phys,
            y=y_phys,
            cr=out["cr"],
            ci=out["ci"],
            pr=out["pr"],
            pi=out["pi"],
        )
    )

    loss_pde = torch.mean(
        rr * rr
        + ri * ri
    )

    # =====================================================
    # Robin boundary loss
    # =====================================================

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
        M_phys,
        alpha_phys,
        yL,
    )

    br, bi = (
        asymptotic_robin_residual(
            M=M_phys,
            alpha=alpha_phys,
            y=yL,
            cr=outL["cr"],
            ci=outL["ci"],
            pr=outL["pr"],
            pi=outL["pi"],
        )
    )

    loss_robin = torch.mean(
        br * br
        + bi * bi
    )

    # =====================================================
    # Joint spectral anchors
    # =====================================================

    M_anchor = tensor(
        anchors[
            "Mach"
        ].to_numpy()[:, None],
        device,
    )

    alpha_anchor = tensor(
        anchors[
            "alpha"
        ].to_numpy()[:, None],
        device,
    )

    cr_ref = tensor(
        anchors[
            "cr_ref"
        ].to_numpy()[:, None],
        device,
    )

    ci_ref = tensor(
        anchors[
            "ci_ref"
        ].to_numpy()[:, None],
        device,
    )

    cr_pred, ci_pred = (
        model.eigenvalue(
            M_anchor,
            alpha_anchor,
        )
    )

    loss_cr = torch.mean(
        (
            cr_pred
            - cr_ref
        ) ** 2
    )

    loss_ci = torch.mean(
        (
            ci_pred
            - ci_ref
        ) ** 2
    )

    # =====================================================
    # Joint modal anchors
    #
    # Per-anchor relative L2^2 so every classical
    # solution has the same statistical weight.
    # =====================================================

    na = len(
        anchors
    )

    ny = len(
        y_anchor
    )

    M_mode = (
        M_anchor
        .repeat_interleave(
            ny,
            dim=0,
        )
    )

    alpha_mode = (
        alpha_anchor
        .repeat_interleave(
            ny,
            dim=0,
        )
    )

    y_mode = tensor(
        np.tile(
            y_anchor,
            na,
        )[:, None],
        device,
    )

    pred_mode = model(
        M_mode,
        alpha_mode,
        y_mode,
    )

    pr_pred = (
        pred_mode[
            "pr"
        ]
        .reshape(
            na,
            ny,
        )
    )

    pi_pred = (
        pred_mode[
            "pi"
        ]
        .reshape(
            na,
            ny,
        )
    )

    pr_ref = tensor(
        P_anchor.real,
        device,
    )

    pi_ref = tensor(
        P_anchor.imag,
        device,
    )

    error_sq = (
        (
            pr_pred
            - pr_ref
        ) ** 2
        +
        (
            pi_pred
            - pi_ref
        ) ** 2
    )

    reference_sq = (
        pr_ref * pr_ref
        +
        pi_ref * pi_ref
    )

    per_anchor_rel_l2_sq = (
        torch.sum(
            error_sq,
            dim=1,
        )
        /
        torch.sum(
            reference_sq,
            dim=1,
        )
    )

    loss_mode = torch.mean(
        per_anchor_rel_l2_sq
    )

    # =====================================================
    # Weak physical penalty:
    # unstable branch must have ci >= 0.
    #
    # Kept as a separate diagnostic term for now.
    # =====================================================

    _, ci_support = (
        model.eigenvalue(
            M_phys,
            alpha_phys,
        )
    )

    loss_ci_negative = torch.mean(
        torch.relu(
            -ci_support
        ) ** 2
    )

    return {
        "pde":
            loss_pde,

        "robin":
            loss_robin,

        "cr_anchor":
            loss_cr,

        "ci_anchor":
            loss_ci,

        "mode_anchor":
            loss_mode,

        "ci_negative":
            loss_ci_negative,
    }


def gradient_norm(
    loss,
    parameters,
):

    grads = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )

    total = torch.zeros(
        (),
        dtype=loss.dtype,
        device=loss.device,
    )

    for grad in grads:

        if grad is not None:

            total = (
                total
                + torch.sum(
                    grad.detach()
                    * grad.detach()
                )
            )

    return float(
        torch.sqrt(
            total
        ).cpu()
    )


def main():

    OUTDIR.mkdir(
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
        device,
    )

    spectrum = pd.read_csv(
        SPECTRUM,
        low_memory=False,
    )

    rows = []

    for branch in [
        "A",
        "B",
    ]:

        cfg = CONFIGS[
            branch
        ]

        support = (
            spectrum[
                spectrum[
                    "branch"
                ]
                == branch
            ][
                [
                    "Mach",
                    "alpha",
                ]
            ]
            .copy()
            .reset_index(
                drop=True
            )
        )

        (
            anchors,
            y_anchor,
            P_anchor,
        ) = load_anchor_reference(
            branch
        )

        print()
        print(
            "=" * 90
        )

        print(
            "BRANCH",
            branch,
        )

        print(
            "=" * 90
        )

        print(
            "support points:",
            len(support),
        )

        print(
            "anchors:",
            len(anchors),
        )

        print(
            "anchor y points:",
            len(y_anchor),
        )

        for seed in SEEDS:

            print(
                f"{branch} seed={seed}"
            )

            torch.manual_seed(
                seed
            )

            if torch.cuda.is_available():

                torch.cuda.manual_seed_all(
                    seed
                )

            model = GlobalKHPINN(
                branch=branch,
                **cfg,
            ).to(
                device=device,
                dtype=DTYPE,
            )

            losses = build_losses(
                branch=branch,
                model=model,
                support=support,
                anchors=anchors,
                y_anchor=y_anchor,
                P_anchor=P_anchor,
                seed=seed,
                device=device,
            )

            parameters = [
                p
                for p in model.parameters()
                if p.requires_grad
            ]

            for name, loss in (
                losses.items()
            ):

                value = float(
                    loss.detach().cpu()
                )

                gnorm = gradient_norm(
                    loss,
                    parameters,
                )

                rows.append(
                    {
                        "branch":
                            branch,

                        "seed":
                            seed,

                        "loss":
                            name,

                        "raw_loss":
                            value,

                        "gradient_norm":
                            gnorm,
                    }
                )

                print(
                    f"  {name:14s} "
                    f"loss={value:.6e} "
                    f"|grad|={gnorm:.6e}"
                )

            del losses
            del model

            if torch.cuda.is_available():

                torch.cuda.empty_cache()

    raw = pd.DataFrame(
        rows
    )

    raw.to_csv(
        OUTDIR
        / "C13D_RAW_CALIBRATION.csv",
        index=False,
    )

    # Hard numerical-stability audit.
    #
    # A calibration run with an enormous gradient is
    # not scientifically usable even when all values
    # remain technically finite.
    GRADIENT_NORM_HARD_MAX = 1e8

    unstable = raw[
        (~np.isfinite(
            raw["gradient_norm"]
        ))
        |
        (
            raw["gradient_norm"]
            > GRADIENT_NORM_HARD_MAX
        )
    ].copy()

    summaries = []

    for branch in [
        "A",
        "B",
    ]:

        g = raw[
            raw["branch"]
            == branch
        ]

        median_grad = (
            g.groupby(
                "loss"
            )[
                "gradient_norm"
            ]
            .median()
            .to_dict()
        )

        pde_grad = (
            median_grad[
                "pde"
            ]
        )

        for loss_name, gg in (
            g.groupby(
                "loss"
            )
        ):

            median_loss = float(
                gg[
                    "raw_loss"
                ].median()
            )

            med_grad = float(
                gg[
                    "gradient_norm"
                ].median()
            )

            if med_grad > 1e-14:

                candidate = (
                    pde_grad
                    / med_grad
                )

                clipped = float(
                    np.clip(
                        candidate,
                        1e-3,
                        1e3,
                    )
                )

            else:

                candidate = np.nan
                clipped = np.nan

            summaries.append(
                {
                    "branch":
                        branch,

                    "loss":
                        loss_name,

                    "median_raw_loss":
                        median_loss,

                    "min_raw_loss":
                        float(
                            gg[
                                "raw_loss"
                            ].min()
                        ),

                    "max_raw_loss":
                        float(
                            gg[
                                "raw_loss"
                            ].max()
                        ),

                    "median_gradient_norm":
                        med_grad,

                    "min_gradient_norm":
                        float(
                            gg[
                                "gradient_norm"
                            ].min()
                        ),

                    "max_gradient_norm":
                        float(
                            gg[
                                "gradient_norm"
                            ].max()
                        ),

                    "candidate_weight_vs_pde":
                        candidate,

                    "candidate_weight_clipped":
                        clipped,
                }
            )

    summary = pd.DataFrame(
        summaries
    )

    summary.to_csv(
        OUTDIR
        / "C13D_SUMMARY.csv",
        index=False,
    )

    status = {
        "stage":
            "C13d_loss_scale_calibration",

        "status":
            (
                "PASS"
                if len(unstable) == 0
                else "FAIL"
            ),

        "gradient_norm_hard_max":
            GRADIENT_NORM_HARD_MAX,

        "n_unstable_gradient_rows":
            int(
                len(unstable)
            ),

        "unstable_gradient_rows":
            unstable.to_dict(
                orient="records"
            ),

        "device":
            str(
                device
            ),

        "dtype":
            str(
                DTYPE
            ),

        "branches":
            [
                "A",
                "B",
            ],

        "anchor_budget":
            16,

        "joint_anchor_supervision":
            [
                "cr",
                "ci",
                "gauge-normalized pressure mode",
            ],

        "physics_collocation":
            {
                "n":
                    N_PHYS,

                "parameter_sampling":
                    (
                        "uniform sample of coordinate "
                        "locations from frozen C11 branch "
                        "support; no non-anchor spectral "
                        "or modal values used"
                    ),

                "y_sampling":
                    {
                        "central":
                            [
                                N_PHYS_CENTRAL,
                                0.0,
                                Y_CENTRAL_MAX,
                            ],

                        "outer":
                            [
                                N_PHYS_OUTER,
                                Y_CENTRAL_MAX,
                                Y_EXTENT,
                            ],
                    },
            },

        "seeds":
            SEEDS,

        "losses":
            [
                "pde",
                "robin",
                "cr_anchor",
                "ci_anchor",
                "mode_anchor",
                "ci_negative",
            ],

        "candidate_weights_are_diagnostic_only":
            True,

        "final_loss_weights_selected":
            False,
    }

    (
        OUTDIR
        / "C13D_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print()
    print(
        "=" * 115
    )

    print(
        "C13d — LOSS CALIBRATION SUMMARY"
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
        json.dumps(
            status,
            indent=2,
        )
    )

    if len(unstable) != 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
