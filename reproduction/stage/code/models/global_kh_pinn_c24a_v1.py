#!/usr/bin/env python3

import torch
from torch import nn


class MLP(nn.Module):

    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim=160,
        depth=4,
    ):
        super().__init__()

        layers = []

        d = input_dim

        for _ in range(depth):

            layers.append(
                nn.Linear(
                    d,
                    hidden_dim,
                )
            )

            layers.append(
                nn.Tanh()
            )

            d = hidden_dim

        layers.append(
            nn.Linear(
                d,
                output_dim,
            )
        )

        self.net = nn.Sequential(
            *layers
        )

        self._initialize()

    def _initialize(self):

        for module in self.modules():

            if isinstance(
                module,
                nn.Linear,
            ):

                nn.init.xavier_normal_(
                    module.weight
                )

                nn.init.zeros_(
                    module.bias
                )

    def forward(
        self,
        x,
    ):

        return self.net(x)


class GlobalKHPINN(nn.Module):

    def __init__(
        self,
        *,
        branch,
        M_min,
        M_max,
        alpha_min,
        alpha_max,
        y_extent=15.0,
        gauge_y=1.0,
        latent_dim=96,
        encoder_hidden=160,
        encoder_depth=3,
        spectral_hidden=128,
        spectral_depth=2,
        mode_hidden=160,
        mode_depth=4,
    ):
        super().__init__()

        if branch not in {
            "A",
            "B",
        }:
            raise ValueError(
                f"Unknown branch {branch}"
            )

        self.branch = branch

        self.M_min = float(
            M_min
        )

        self.M_max = float(
            M_max
        )

        self.alpha_min = float(
            alpha_min
        )

        self.alpha_max = float(
            alpha_max
        )

        self.y_extent = float(
            y_extent
        )

        self.gauge_y = float(
            gauge_y
        )

        self.encoder = MLP(
            input_dim=2,
            output_dim=latent_dim,
            hidden_dim=encoder_hidden,
            depth=encoder_depth,
        )

        # cr, ci are functions ONLY of (M, alpha).
        self.spectral_head = MLP(
            input_dim=latent_dim,
            output_dim=2,
            hidden_dim=spectral_hidden,
            depth=spectral_depth,
        )

        # q_r, q_i depend on (latent(M,alpha), y^2).
        self.mode_head = MLP(
            input_dim=latent_dim + 1,
            output_dim=2,
            hidden_dim=mode_hidden,
            depth=mode_depth,
        )

    def normalize_parameters(
        self,
        M,
        alpha,
    ):

        Mn = (
            2.0
            * (
                M - self.M_min
            )
            / (
                self.M_max
                - self.M_min
            )
            - 1.0
        )

        an = (
            2.0
            * (
                alpha
                - self.alpha_min
            )
            / (
                self.alpha_max
                - self.alpha_min
            )
            - 1.0
        )

        return torch.cat(
            [
                Mn,
                an,
            ],
            dim=-1,
        )

    def encode(
        self,
        M,
        alpha,
    ):

        x = self.normalize_parameters(
            M,
            alpha,
        )

        return self.encoder(x)

    def eigenvalue(
        self,
        M,
        alpha,
    ):

        z = self.encode(
            M,
            alpha,
        )

        out = self.spectral_head(
            z
        )

        cr = out[..., 0:1]
        ci = out[..., 1:2]
        # C24-A: enforce ci > 0 by construction.
        ci = torch.nn.functional.softplus(ci, beta=10.0)

        return cr, ci

    def mode(
        self,
        M,
        alpha,
        y,
    ):

        z = self.encode(
            M,
            alpha,
        )

        r = (
            y
            / self.y_extent
        )

        t = r * r

        rg = (
            self.gauge_y
            / self.y_extent
        )

        tg = rg * rg

        q_input = torch.cat(
            [
                z,
                t,
            ],
            dim=-1,
        )

        q = self.mode_head(
            q_input
        )

        qr = q[..., 0:1]
        qi = q[..., 1:2]

        if self.branch == "A":

            # Odd pressure branch.
            #
            # Hard constraints:
            #   p(0) = 0
            #   p(-y) = -p(y)
            #   p(gauge_y) = 1
            #
            # No artificial p(L)=0 constraint:
            # decay is imposed separately through
            # the asymptotic Robin condition.
            gauge = torch.as_tensor(
                self.gauge_y,
                dtype=y.dtype,
                device=y.device,
            )

            base = (
                torch.tanh(y)
                / torch.tanh(gauge)
            )

            factor = (
                r
                * (t - tg)
            )

        else:

            # Even pressure branch.
            #
            # Hard constraints:
            #   p'(0) = 0
            #   p(-y) = p(y)
            #   p(gauge_y) = 1
            #
            # Again, the far-field condition is Robin.
            base = torch.ones_like(y)

            factor = (
                t - tg
            )

        pr = (
            base
            + factor * qr
        )

        pi = (
            factor * qi
        )

        return pr, pi

    def forward(
        self,
        M,
        alpha,
        y,
    ):

        cr, ci = self.eigenvalue(
            M,
            alpha,
        )

        pr, pi = self.mode(
            M,
            alpha,
            y,
        )

        return {
            "cr": cr,
            "ci": ci,
            "pr": pr,
            "pi": pi,
        }


def jet_U(
    y,
):

    return (
        1.0
        / torch.cosh(y) ** 2
    )


def jet_dU(
    y,
):

    U = jet_U(y)

    return (
        -2.0
        * U
        * torch.tanh(y)
    )


def derivatives(
    value,
    y,
):

    first = torch.autograd.grad(
        value,
        y,
        grad_outputs=torch.ones_like(
            value
        ),
        create_graph=True,
        retain_graph=True,
    )[0]

    second = torch.autograd.grad(
        first,
        y,
        grad_outputs=torch.ones_like(
            first
        ),
        create_graph=True,
        retain_graph=True,
    )[0]

    return first, second


def asymptotic_robin_residual(
    *,
    M,
    alpha,
    y,
    cr,
    ci,
    pr,
    pi,
):

    # Far-field jet:
    #
    # U -> 0, U' -> 0
    #
    # p'' - alpha^2 (1 - M^2 c^2) p = 0
    #
    # Decaying right-hand solution:
    #
    # p' + kappa p = 0
    #
    # kappa = alpha sqrt(1 - M^2 c^2)
    #
    # We construct the complex square root with
    # non-negative real part.

    pr_y = torch.autograd.grad(
        pr,
        y,
        grad_outputs=torch.ones_like(pr),
        create_graph=True,
        retain_graph=True,
    )[0]

    pi_y = torch.autograd.grad(
        pi,
        y,
        grad_outputs=torch.ones_like(pi),
        create_graph=True,
        retain_graph=True,
    )[0]

    # z = 1 - M^2 c^2 = a + i b
    #
    # IMPORTANT:
    # The Robin condition constrains the modal
    # far-field behaviour for the CURRENT eigenvalue,
    # but we deliberately do not backpropagate the
    # Robin loss through kappa(c).
    #
    # d sqrt(z) / dz is singular at z = 0, i.e. near
    # the acoustic turning condition 1-M^2 c^2 = 0.
    # Spectral learning is already provided by the
    # interior PDE and the spectral anchors.
    cr_bc = cr.detach()
    ci_bc = ci.detach()

    a = (
        1.0
        - M * M
        * (
            cr_bc * cr_bc
            - ci_bc * ci_bc
        )
    )

    b = (
        -2.0
        * M * M
        * cr_bc * ci_bc
    )

    modulus = torch.sqrt(
        a * a
        + b * b
    )

    tiny = torch.finfo(
        a.dtype
    ).tiny

    sqrt_real = torch.sqrt(
        torch.clamp(
            0.5
            * (
                modulus + a
            ),
            min=0.0,
        )
        + tiny
    )

    sqrt_imag_abs = torch.sqrt(
        torch.clamp(
            0.5
            * (
                modulus - a
            ),
            min=0.0,
        )
        + tiny
    )

    sign_b = torch.where(
        b >= 0.0,
        torch.ones_like(b),
        -torch.ones_like(b),
    )

    sqrt_imag = (
        sign_b
        * sqrt_imag_abs
    )

    kappa_r = (
        alpha
        * sqrt_real
    )

    kappa_i = (
        alpha
        * sqrt_imag
    )

    # kappa * p
    kp_r = (
        kappa_r * pr
        - kappa_i * pi
    )

    kp_i = (
        kappa_r * pi
        + kappa_i * pr
    )

    residual_r = (
        pr_y
        + kp_r
    )

    residual_i = (
        pi_y
        + kp_i
    )

    return (
        residual_r,
        residual_i,
    )


def multiplied_pressure_residual(
    *,
    M,
    alpha,
    y,
    cr,
    ci,
    pr,
    pi,
):

    pr_y, pr_yy = derivatives(
        pr,
        y,
    )

    pi_y, pi_yy = derivatives(
        pi,
        y,
    )

    U = jet_U(y)
    Up = jet_dU(y)

    # d = U - c
    dr = U - cr
    di = -ci

    # d^2
    d2r = (
        dr * dr
        - di * di
    )

    d2i = (
        2.0
        * dr
        * di
    )

    # h = 1 - M^2 d^2
    hr = (
        1.0
        - M * M * d2r
    )

    hi = (
        -M
        * M
        * d2i
    )

    # d * h
    dhr = (
        dr * hr
        - di * hi
    )

    dhi = (
        dr * hi
        + di * hr
    )

    # d * p''
    t1r = (
        dr * pr_yy
        - di * pi_yy
    )

    t1i = (
        dr * pi_yy
        + di * pr_yy
    )

    # -2 U' p'
    t2r = (
        -2.0
        * Up
        * pr_y
    )

    t2i = (
        -2.0
        * Up
        * pi_y
    )

    # -alpha^2 * d*h*p
    dhpr = (
        dhr * pr
        - dhi * pi
    )

    dhpi = (
        dhr * pi
        + dhi * pr
    )

    t3r = (
        -alpha
        * alpha
        * dhpr
    )

    t3i = (
        -alpha
        * alpha
        * dhpi
    )

    rr = (
        t1r
        + t2r
        + t3r
    )

    ri = (
        t1i
        + t2i
        + t3i
    )

    return rr, ri
