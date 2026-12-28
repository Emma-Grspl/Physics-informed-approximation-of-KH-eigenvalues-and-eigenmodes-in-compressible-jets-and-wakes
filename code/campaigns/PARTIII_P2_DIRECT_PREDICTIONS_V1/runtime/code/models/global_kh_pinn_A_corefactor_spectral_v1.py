"""C27-A: low-alpha spectral factorization.

Empirical inductive bias:
    cr = alpha * f_theta(M, alpha)
    ci = sqrt(alpha) * g_theta(M, alpha)

The original A core-factor modal ansatz is unchanged.
"""

import torch

from code.models.global_kh_pinn_A_corefactor import (
    GlobalKHPINNACoreFactor,
)


class GlobalKHPINNACoreFactorSpectralV1(
    GlobalKHPINNACoreFactor
):
    def eigenvalue(self, M, alpha):
        cr_raw, ci_raw = super().eigenvalue(M, alpha)

        a = torch.as_tensor(
            alpha,
            dtype=cr_raw.dtype,
            device=cr_raw.device,
        )

        if (
            a.ndim == 1
            and cr_raw.ndim == 2
            and cr_raw.shape == (a.shape[0], 1)
        ):
            a = a.unsqueeze(-1)

        a = torch.clamp_min(a, 0.0)

        cr = a * cr_raw
        ci = torch.sqrt(a) * ci_raw

        if cr.shape != cr_raw.shape:
            raise RuntimeError("Unexpected cr broadcasting")

        if ci.shape != ci_raw.shape:
            raise RuntimeError("Unexpected ci broadcasting")

        return cr, ci
