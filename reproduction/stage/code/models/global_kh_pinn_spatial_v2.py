#!/usr/bin/env python3

import torch

from code.models.global_kh_pinn import (
    GlobalKHPINN,
    MLP,
)


class GlobalKHPINNSpatialV2(
    GlobalKHPINN
):

    def __init__(
        self,
        *,
        spatial_features="dual",
        center_scale=2.0,
        latent_dim=96,
        mode_hidden=160,
        mode_depth=4,
        **kwargs,
    ):

        super().__init__(
            latent_dim=latent_dim,
            mode_hidden=mode_hidden,
            mode_depth=mode_depth,
            **kwargs,
        )

        if spatial_features not in {
            "dual",
        }:

            raise ValueError(
                "SpatialV2 currently expects "
                "spatial_features='dual'."
            )

        self.spatial_features = (
            spatial_features
        )

        self.center_scale = float(
            center_scale
        )

        # latent(M,alpha)
        # + global y^2 coordinate
        # + center-resolved y^2 coordinate
        self.mode_head = MLP(
            input_dim=latent_dim + 2,
            output_dim=2,
            hidden_dim=mode_hidden,
            depth=mode_depth,
        )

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

        t_global = (
            r * r
        )

        y2 = (
            y * y
        )

        t_center = (
            y2
            /
            (
                y2
                + self.center_scale
                * self.center_scale
            )
        )

        rg = (
            self.gauge_y
            / self.y_extent
        )

        tg = (
            rg * rg
        )

        q_input = torch.cat(
            [
                z,
                t_global,
                t_center,
            ],
            dim=-1,
        )

        q = self.mode_head(
            q_input
        )

        qr = q[
            ...,
            0:1,
        ]

        qi = q[
            ...,
            1:2,
        ]

        if self.branch == "A":

            gauge = torch.as_tensor(
                self.gauge_y,
                dtype=y.dtype,
                device=y.device,
            )

            base = (
                torch.tanh(y)
                /
                torch.tanh(gauge)
            )

            factor = (
                r
                * (
                    t_global
                    - tg
                )
            )

        else:

            base = torch.ones_like(
                y
            )

            factor = (
                t_global
                - tg
            )

        pr = (
            base
            + factor * qr
        )

        pi = (
            factor * qi
        )

        return (
            pr,
            pi,
        )
