from __future__ import annotations

import torch


def xi_to_y(
    xi,
    scale,
):

    scale = torch.as_tensor(
        scale,
        dtype=xi.dtype,
        device=xi.device,
    )

    return (
        scale
        * xi
        / (
            1.0
            - xi.square()
        )
    )


def y_to_xi(
    y,
    scale,
):

    scale = torch.as_tensor(
        scale,
        dtype=y.dtype,
        device=y.device,
    )

    return (
        2.0
        * y
        / (
            scale
            + torch.sqrt(
                scale.square()
                + 4.0
                * y.square()
            )
        )
    )


def dy_dxi(
    xi,
    scale,
):

    scale = torch.as_tensor(
        scale,
        dtype=xi.dtype,
        device=xi.device,
    )

    return (
        scale
        * (
            1.0
            + xi.square()
        )
        / (
            1.0
            - xi.square()
        ).square()
    )


def bickley_velocity(
    y,
):

    # Stable sech²(y)
    e = torch.exp(
        -2.0
        * torch.abs(y)
    )

    return (
        4.0
        * e
        / (
            1.0
            + e
        ).square()
    )


def bickley_velocity_y(
    y,
):

    U = bickley_velocity(
        y
    )

    return (
        -2.0
        * U
        * torch.tanh(y)
    )


def differentiate(
    values,
    coordinate,
):

    return torch.autograd.grad(
        values,
        coordinate,
        grad_outputs=torch.ones_like(
            values
        ),
        create_graph=True,
        retain_graph=True,
    )[0]


def positive_real_sqrt(
    z,
):

    root = torch.sqrt(
        z
    )

    flip = (
        (root.real < 0.0)
        |
        (
            root.real.abs()
            < 1.0e-12
        )
        & (
            root.imag < 0.0
        )
    )

    return torch.where(
        flip,
        -root,
        root,
    )


def direct_pressure_residuals(
    model,
    xi,
    alpha,
    mach,
):

    if not xi.requires_grad:
        xi = (
            xi.clone()
            .detach()
            .requires_grad_(True)
        )

    pred = model(
        xi,
        alpha,
        mach,
    )

    pr = pred[:, 0:1]
    pi = pred[:, 1:2]

    vr = pred[:, 2:3]
    vi = pred[:, 3:4]

    jac = dy_dxi(
        xi,
        model.get_mapping_scale(),
    )

    pr_y = (
        differentiate(
            pr,
            xi,
        )
        / jac
    )

    pi_y = (
        differentiate(
            pi,
            xi,
        )
        / jac
    )

    vr_y = (
        differentiate(
            vr,
            xi,
        )
        / jac
    )

    vi_y = (
        differentiate(
            vi,
            xi,
        )
        / jac
    )

    p = torch.complex(
        pr,
        pi,
    )

    v = torch.complex(
        vr,
        vi,
    )

    p_y = torch.complex(
        pr_y,
        pi_y,
    )

    v_y = torch.complex(
        vr_y,
        vi_y,
    )

    y = xi_to_y(
        xi,
        model.get_mapping_scale(),
    )

    U = bickley_velocity(
        y
    )

    Uy = bickley_velocity_y(
        y
    )

    cr, ci = (
        model.get_spectrum(
            alpha,
            mach,
        )
    )

    U_minus_c = torch.complex(
        U - cr,
        -ci,
    )

    R = (
        torch.ones_like(
            U_minus_c
        )
        - mach.square()
        * U_minus_c.square()
    )

    alpha2 = (
        alpha.square()
    )

    compatibility = (
        p_y
        - v
    )

    inner = (
        v_y
        - alpha2
        * R
        * p
    )

    ode = (
        U_minus_c
        * inner
        - 2.0
        * Uy
        * v
    )

    compatibility_scale = (
        1.0
        + torch.abs(p_y)
        + torch.abs(v)
    ).detach()

    ode_scale = (
        1.0
        + torch.abs(
            U_minus_c
        )
        * (
            torch.abs(v_y)
            + alpha2
            * torch.abs(R)
            * torch.abs(p)
        )
        + 2.0
        * torch.abs(Uy)
        * torch.abs(v)
    ).detach()

    loss_compatibility = (
        (
            compatibility.real
            / compatibility_scale
        ).square()
        +
        (
            compatibility.imag
            / compatibility_scale
        ).square()
    ).mean()

    loss_ode = (
        (
            ode.real
            / ode_scale
        ).square()
        +
        (
            ode.imag
            / ode_scale
        ).square()
    ).mean()

    return {
        "loss_compatibility":
            loss_compatibility,

        "loss_ode":
            loss_ode,

        "y": y,

        "p": p,

        "v": v,

        "cr": cr,

        "ci": ci,
    }


def center_losses(
    model,
    alpha,
    mach,
    *,
    parity: str,
):

    xi = torch.zeros_like(
        alpha
    )

    pred = model(
        xi,
        alpha,
        mach,
    )

    pr = pred[:, 0:1]
    pi = pred[:, 1:2]

    vr = pred[:, 2:3]
    vi = pred[:, 3:4]

    if parity == "odd":

        # Gauge:
        # p(0)=0, p'(0)=1.
        p_target_r = (
            torch.zeros_like(pr)
        )

        p_target_i = (
            torch.zeros_like(pi)
        )

        v_target_r = (
            torch.ones_like(vr)
        )

        v_target_i = (
            torch.zeros_like(vi)
        )

    elif parity == "even":

        # Gauge:
        # p(0)=1, p'(0)=0.
        p_target_r = (
            torch.ones_like(pr)
        )

        p_target_i = (
            torch.zeros_like(pi)
        )

        v_target_r = (
            torch.zeros_like(vr)
        )

        v_target_i = (
            torch.zeros_like(vi)
        )

    else:
        raise ValueError(
            f"Unknown parity: {parity}"
        )

    loss_p = (
        (
            pr - p_target_r
        ).square().mean()
        +
        (
            pi - p_target_i
        ).square().mean()
    )

    loss_v = (
        (
            vr - v_target_r
        ).square().mean()
        +
        (
            vi - v_target_i
        ).square().mean()
    )

    return {
        "loss_center_p":
            loss_p,

        "loss_center_v":
            loss_v,
    }


def farfield_loss(
    model,
    alpha,
    mach,
    *,
    xi_boundary: float,
):

    xi = torch.full_like(
        alpha,
        float(
            xi_boundary
        ),
    )

    pred = model(
        xi,
        alpha,
        mach,
    )

    p = torch.complex(
        pred[:, 0:1],
        pred[:, 1:2],
    )

    v = torch.complex(
        pred[:, 2:3],
        pred[:, 3:4],
    )

    cr, ci = (
        model.get_spectrum(
            alpha,
            mach,
        )
    )

    c = torch.complex(
        cr,
        ci,
    )

    # Jet far field U -> 0.
    R_inf = (
        torch.ones_like(c)
        - mach.square()
        * c.square()
    )

    lam = (
        torch.complex(
            alpha,
            torch.zeros_like(alpha),
        )
        * positive_real_sqrt(
            R_inf
        )
    )

    # Right decaying solution:
    # p' / p = -lambda.
    residual = (
        v
        + lam
        * p
    )

    scale = (
        1.0
        + torch.abs(v)
        + torch.abs(
            lam * p
        )
    ).detach()

    loss = (
        (
            residual.real
            / scale
        ).square()
        +
        (
            residual.imag
            / scale
        ).square()
    ).mean()

    return {
        "loss_farfield":
            loss,
    }
