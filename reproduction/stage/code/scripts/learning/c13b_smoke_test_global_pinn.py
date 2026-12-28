#!/usr/bin/env python3

from pathlib import Path
import json

import torch

from code.models.global_kh_pinn import (
    GlobalKHPINN,
    multiplied_pressure_residual,
    asymptotic_robin_residual,
)


ROOT = Path(__file__).resolve().parents[3]

OUTDIR = (
    ROOT
    / "results/learning/global_pinn/C13b"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

torch.manual_seed(12345)

dtype = torch.float64

configs = {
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

results = {}

for branch in ["A", "B"]:

    cfg = configs[branch]

    model = GlobalKHPINN(
        branch=branch,
        **cfg,
    ).to(dtype)

    n = 64

    M = (
        cfg["M_min"]
        +
        (
            cfg["M_max"]
            - cfg["M_min"]
        )
        * torch.rand(
            n,
            1,
            dtype=dtype,
        )
    )

    alpha = (
        cfg["alpha_min"]
        +
        (
            cfg["alpha_max"]
            - cfg["alpha_min"]
        )
        * torch.rand(
            n,
            1,
            dtype=dtype,
        )
    )

    # --------------------------------------------------
    # Exact gauge p(1) = 1 + 0i
    # --------------------------------------------------

    yg = torch.full(
        (n, 1),
        1.0,
        dtype=dtype,
        requires_grad=True,
    )

    pg = model(
        M,
        alpha,
        yg,
    )

    gauge_error = max(
        torch.max(
            torch.abs(
                pg["pr"] - 1.0
            )
        ).item(),
        torch.max(
            torch.abs(
                pg["pi"]
            )
        ).item(),
    )

    # --------------------------------------------------
    # Exact parity
    # --------------------------------------------------

    y0 = (
        14.5
        * torch.rand(
            n,
            1,
            dtype=dtype,
        )
    )

    yp = (
        y0.clone()
        .requires_grad_(True)
    )

    yn = (
        (-y0)
        .clone()
        .requires_grad_(True)
    )

    pp = model(
        M,
        alpha,
        yp,
    )

    pn = model(
        M,
        alpha,
        yn,
    )

    if branch == "A":

        parity_error = max(
            torch.max(
                torch.abs(
                    pp["pr"]
                    + pn["pr"]
                )
            ).item(),
            torch.max(
                torch.abs(
                    pp["pi"]
                    + pn["pi"]
                )
            ).item(),
        )

    else:

        parity_error = max(
            torch.max(
                torch.abs(
                    pp["pr"]
                    - pn["pr"]
                )
            ).item(),
            torch.max(
                torch.abs(
                    pp["pi"]
                    - pn["pi"]
                )
            ).item(),
        )

    # --------------------------------------------------
    # Center condition
    # --------------------------------------------------

    yc = torch.zeros(
        n,
        1,
        dtype=dtype,
        requires_grad=True,
    )

    pc = model(
        M,
        alpha,
        yc,
    )

    if branch == "A":

        center_error = max(
            torch.max(
                torch.abs(
                    pc["pr"]
                )
            ).item(),
            torch.max(
                torch.abs(
                    pc["pi"]
                )
            ).item(),
        )

    else:

        dpr = torch.autograd.grad(
            pc["pr"],
            yc,
            grad_outputs=torch.ones_like(
                pc["pr"]
            ),
            create_graph=True,
            retain_graph=True,
        )[0]

        dpi = torch.autograd.grad(
            pc["pi"],
            yc,
            grad_outputs=torch.ones_like(
                pc["pi"]
            ),
            create_graph=True,
            retain_graph=True,
        )[0]

        center_error = max(
            torch.max(
                torch.abs(dpr)
            ).item(),
            torch.max(
                torch.abs(dpi)
            ).item(),
        )

    # --------------------------------------------------
    # Interior PDE
    # --------------------------------------------------

    yphys = (
        14.9
        * torch.rand(
            n,
            1,
            dtype=dtype,
        )
    )

    yphys.requires_grad_(True)

    out = model(
        M,
        alpha,
        yphys,
    )

    rr, ri = (
        multiplied_pressure_residual(
            M=M,
            alpha=alpha,
            y=yphys,
            cr=out["cr"],
            ci=out["ci"],
            pr=out["pr"],
            pi=out["pi"],
        )
    )

    pde_finite = bool(
        torch.isfinite(rr).all()
        and
        torch.isfinite(ri).all()
    )

    pde_loss = torch.mean(
        rr * rr
        + ri * ri
    )

    # --------------------------------------------------
    # Far-field asymptotic Robin operator at y=L
    #
    # Random untrained model is NOT expected to make
    # this residual zero; it only needs to be finite and
    # differentiable here.
    # --------------------------------------------------

    yL = torch.full(
        (n, 1),
        15.0,
        dtype=dtype,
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

    robin_finite = bool(
        torch.isfinite(br).all()
        and
        torch.isfinite(bi).all()
    )

    robin_loss = torch.mean(
        br * br
        + bi * bi
    )

    total_test_loss = (
        pde_loss
        + robin_loss
    )

    total_test_loss.backward()

    gradients_finite = all(
        parameter.grad is None
        or torch.isfinite(
            parameter.grad
        ).all().item()
        for parameter
        in model.parameters()
    )

    results[branch] = {
        "gauge_error":
            float(gauge_error),

        "parity_error":
            float(parity_error),

        "center_error":
            float(center_error),

        "pde_residual_finite":
            pde_finite,

        "robin_residual_finite":
            robin_finite,

        "parameter_gradients_finite":
            bool(
                gradients_finite
            ),

        "initial_random_pde_loss":
            float(
                pde_loss.detach()
            ),

        "initial_random_robin_loss":
            float(
                robin_loss.detach()
            ),
    }


failures = []

for branch, r in results.items():

    if r["gauge_error"] > 1e-12:
        failures.append(
            f"{branch}: gauge"
        )

    if r["parity_error"] > 1e-12:
        failures.append(
            f"{branch}: parity"
        )

    if r["center_error"] > 1e-12:
        failures.append(
            f"{branch}: center"
        )

    if not r[
        "pde_residual_finite"
    ]:
        failures.append(
            f"{branch}: PDE"
        )

    if not r[
        "robin_residual_finite"
    ]:
        failures.append(
            f"{branch}: Robin"
        )

    if not r[
        "parameter_gradients_finite"
    ]:
        failures.append(
            f"{branch}: gradients"
        )


status = {
    "stage":
        "C13b_global_pinn_structural_smoke_test",

    "status":
        (
            "PASS"
            if not failures
            else "FAIL"
        ),

    "gauge_y":
        1.0,

    "y_extent":
        15.0,

    "architecture":
        {
            "latent_dim":
                96,
            "encoder_hidden":
                160,
            "encoder_depth":
                3,
            "spectral_hidden":
                128,
            "spectral_depth":
                2,
            "mode_hidden":
                160,
            "mode_depth":
                4,
            "activation":
                "tanh",
        },

    "hard_constraints":
        [
            "pressure parity",
            "center parity condition",
            "p(y=1)=1 gauge",
        ],

    "soft_physics_constraints":
        [
            "interior pressure ODE",
            "asymptotic Robin condition at y=15",
        ],

    "training_pde":
        (
            "denominator-free multiplied "
            "pressure equation"
        ),

    "far_field_condition":
        (
            "p_y + alpha*sqrt(1-M^2*c^2)*p = 0"
        ),

    "results":
        results,

    "failures":
        failures,
}

(
    OUTDIR
    / "C13B_STATUS.json"
).write_text(
    json.dumps(
        status,
        indent=2,
    )
    + "\n"
)

print(
    json.dumps(
        status,
        indent=2,
    )
)

if failures:
    raise SystemExit(2)
