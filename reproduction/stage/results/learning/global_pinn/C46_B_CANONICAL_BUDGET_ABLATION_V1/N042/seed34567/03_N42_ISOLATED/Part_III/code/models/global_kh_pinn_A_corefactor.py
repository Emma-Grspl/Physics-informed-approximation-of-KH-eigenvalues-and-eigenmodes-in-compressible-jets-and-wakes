#!/usr/bin/env python3

import torch

from code.models.global_kh_pinn import (
    GlobalKHPINN,
)


class GlobalKHPINNACoreFactor(
    GlobalKHPINN
):

    def __init__(
        self,
        *,
        core_scale=2.0,
        **kwargs,
    ):

        super().__init__(
            **kwargs,
        )

        if self.branch != "A":
            raise ValueError(
                "GlobalKHPINNACoreFactor "
                "is defined for branch A only."
            )

        self.core_scale = float(
            core_scale
        )

        if self.core_scale <= 0.0:
            raise ValueError(
                "core_scale must be positive."
            )

    def mode(
        self,
        M,
        alpha,
        y,
    ):

        # Same latent representation and same
        # modal-head input as the baseline.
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

        q = self.mode_head(
            torch.cat(
                [
                    z,
                    t_global,
                ],
                dim=-1,
            )
        )

        qr = q[
            ...,
            0:1,
        ]

        qi = q[
            ...,
            1:2,
        ]

        gauge_y = torch.as_tensor(
            self.gauge_y,
            dtype=y.dtype,
            device=y.device,
        )

        # -------------------------------------------------
        # Hard odd/gauge constraints
        # -------------------------------------------------

        base = (
            torch.tanh(y)
            /
            torch.tanh(
                gauge_y
            )
        )

        y2 = y * y

        yc2 = (
            self.core_scale
            * self.core_scale
        )

        s = (
            y2
            /
            (
                y2
                + yc2
            )
        )

        sg = (
            gauge_y
            * gauge_y
            /
            (
                gauge_y
                * gauge_y
                + yc2
            )
        )

        # Odd, bounded, zero at y=0 and y=gauge_y.
        factor = (
            torch.tanh(y)
            * (
                s - sg
            )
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
