from __future__ import annotations

import math

import torch
from torch import nn


def build_mlp(
    input_dim: int,
    output_dim: int,
    *,
    width: int,
    depth: int,
) -> nn.Sequential:

    layers = []
    current = input_dim

    for _ in range(depth):
        linear = nn.Linear(
            current,
            width,
        )

        nn.init.xavier_normal_(
            linear.weight,
            gain=nn.init.calculate_gain(
                "tanh"
            ),
        )

        nn.init.zeros_(
            linear.bias
        )

        layers.extend(
            [
                linear,
                nn.Tanh(),
            ]
        )

        current = width

    output = nn.Linear(
        current,
        output_dim,
    )

    nn.init.xavier_normal_(
        output.weight,
        gain=0.25,
    )

    nn.init.zeros_(
        output.bias
    )

    layers.append(
        output
    )

    return nn.Sequential(
        *layers
    )


class FourierEncoding(nn.Module):

    def __init__(
        self,
        n_frequencies: int,
    ) -> None:
        super().__init__()

        freq = (
            math.pi
            * torch.arange(
                1,
                n_frequencies + 1,
                dtype=torch.get_default_dtype(),
            )
        )

        self.register_buffer(
            "frequencies",
            freq.view(1, -1),
        )

    @property
    def output_dim(self) -> int:
        return (
            2
            * int(
                self.frequencies.shape[1]
            )
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        phase = (
            x
            * self.frequencies
        )

        return torch.cat(
            [
                torch.sin(phase),
                torch.cos(phase),
            ],
            dim=-1,
        )


class SpectralNet(nn.Module):

    def __init__(
        self,
        *,
        alpha_min: float,
        alpha_max: float,
        mach_min: float,
        mach_max: float,
        width: int,
        depth: int,
        cr_min: float,
        cr_max: float,
        ci_floor: float,
        ci_max: float,
    ) -> None:

        super().__init__()

        for name, value in (
            ("alpha_min", alpha_min),
            ("alpha_max", alpha_max),
            ("mach_min", mach_min),
            ("mach_max", mach_max),
        ):
            self.register_buffer(
                name,
                torch.tensor(
                    float(value)
                ),
            )

        self.register_buffer(
            "cr_mid",
            torch.tensor(
                0.5
                * (
                    cr_min
                    + cr_max
                )
            ),
        )

        self.register_buffer(
            "cr_half_range",
            torch.tensor(
                0.5
                * (
                    cr_max
                    - cr_min
                )
            ),
        )

        self.register_buffer(
            "ci_floor",
            torch.tensor(
                float(ci_floor)
            ),
        )

        self.register_buffer(
            "ci_max",
            torch.tensor(
                float(ci_max)
            ),
        )

        # a, a², a³, M, M², aM
        self.net = build_mlp(
            6,
            2,
            width=width,
            depth=depth,
        )

    def normalize_alpha(
        self,
        alpha: torch.Tensor,
    ) -> torch.Tensor:

        return (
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

    def normalize_mach(
        self,
        mach: torch.Tensor,
    ) -> torch.Tensor:

        return (
            2.0
            * (
                mach
                - self.mach_min
            )
            / (
                self.mach_max
                - self.mach_min
            )
            - 1.0
        )

    def forward(
        self,
        alpha: torch.Tensor,
        mach: torch.Tensor,
    ):

        a = self.normalize_alpha(
            alpha
        )

        m = self.normalize_mach(
            mach
        )

        features = torch.cat(
            [
                a,
                a.square(),
                a.pow(3),
                m,
                m.square(),
                a * m,
            ],
            dim=-1,
        )

        raw = self.net(
            features
        )

        cr = (
            self.cr_mid
            + self.cr_half_range
            * torch.tanh(
                raw[:, 0:1]
            )
        )

        ci = (
            self.ci_floor
            + self.ci_max
            * torch.sigmoid(
                raw[:, 1:2]
            )
        )

        return cr, ci


class ModalNet(nn.Module):

    """
    Half-domain modal network.

    (xi, alpha, Mach)
        -> (Re p, Im p, Re v, Im v)

    with v = dp/dy enforced by physics.
    """

    def __init__(
        self,
        *,
        alpha_min: float,
        alpha_max: float,
        mach_min: float,
        mach_max: float,
        xi_max: float,
        width: int,
        depth: int,
        n_frequencies: int,
    ) -> None:

        super().__init__()

        for name, value in (
            ("alpha_min", alpha_min),
            ("alpha_max", alpha_max),
            ("mach_min", mach_min),
            ("mach_max", mach_max),
            ("xi_max", xi_max),
        ):
            self.register_buffer(
                name,
                torch.tensor(
                    float(value)
                ),
            )

        self.encoding = (
            FourierEncoding(
                n_frequencies
            )
        )

        # xi, a, M, aM + Fourier
        input_dim = (
            4
            + self.encoding.output_dim
        )

        self.net = build_mlp(
            input_dim,
            4,
            width=width,
            depth=depth,
        )

    def normalize_alpha(
        self,
        alpha,
    ):
        return (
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

    def normalize_mach(
        self,
        mach,
    ):
        return (
            2.0
            * (
                mach
                - self.mach_min
            )
            / (
                self.mach_max
                - self.mach_min
            )
            - 1.0
        )

    def forward(
        self,
        xi,
        alpha,
        mach,
    ):

        x = (
            xi
            / self.xi_max
        )

        a = self.normalize_alpha(
            alpha
        )

        m = self.normalize_mach(
            mach
        )

        features = torch.cat(
            [
                x,
                a,
                m,
                a * m,
                self.encoding(x),
            ],
            dim=-1,
        )

        return self.net(
            features
        )


class JetDirectPINN(nn.Module):

    def __init__(
        self,
        *,
        alpha_min: float,
        alpha_max: float,
        mach_min: float,
        mach_max: float,
        xi_max: float,
        mapping_scale: float,
        spectral_width: int,
        spectral_depth: int,
        modal_width: int,
        modal_depth: int,
        n_frequencies: int,
        cr_min: float,
        cr_max: float,
        ci_floor: float,
        ci_max: float,
    ) -> None:

        super().__init__()

        self.register_buffer(
            "xi_max",
            torch.tensor(
                float(xi_max)
            ),
        )

        self.register_buffer(
            "mapping_scale",
            torch.tensor(
                float(mapping_scale)
            ),
        )

        self.spectral_net = (
            SpectralNet(
                alpha_min=alpha_min,
                alpha_max=alpha_max,
                mach_min=mach_min,
                mach_max=mach_max,
                width=spectral_width,
                depth=spectral_depth,
                cr_min=cr_min,
                cr_max=cr_max,
                ci_floor=ci_floor,
                ci_max=ci_max,
            )
        )

        self.modal_net = (
            ModalNet(
                alpha_min=alpha_min,
                alpha_max=alpha_max,
                mach_min=mach_min,
                mach_max=mach_max,
                xi_max=xi_max,
                width=modal_width,
                depth=modal_depth,
                n_frequencies=n_frequencies,
            )
        )

    def get_spectrum(
        self,
        alpha,
        mach,
    ):
        return self.spectral_net(
            alpha,
            mach,
        )

    def get_cr(
        self,
        alpha,
        mach,
    ):
        return self.get_spectrum(
            alpha,
            mach,
        )[0]

    def get_ci(
        self,
        alpha,
        mach,
    ):
        return self.get_spectrum(
            alpha,
            mach,
        )[1]

    def forward(
        self,
        xi,
        alpha,
        mach,
    ):
        return self.modal_net(
            xi,
            alpha,
            mach,
        )

    def get_mapping_scale(self):
        return self.mapping_scale

    def spectral_parameters(self):
        return (
            self.spectral_net
            .parameters()
        )

    def modal_parameters(self):
        return (
            self.modal_net
            .parameters()
        )
