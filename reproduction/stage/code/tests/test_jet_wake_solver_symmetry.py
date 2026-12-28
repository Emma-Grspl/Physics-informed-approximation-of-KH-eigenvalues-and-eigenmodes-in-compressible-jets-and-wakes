from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "code" / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from base_flows.profiles import (
    BickleyJet,
    BickleyWake,
)

from classical_solver.riccati_shooting import (
    DEFAULT_FALLBACKS,
    asymptotic_gamma,
    coefficients,
    matching_residual,
)


JET = BickleyJet()
WAKE = BickleyWake()


def transformed_wake_eigenvalue(c_jet: complex) -> complex:
    """
    Mapping associated with

        U_wake = 1 - U_jet.

    For an unstable jet value
        c_J = cr + i ci,

    the corresponding unstable wake value is

        c_W = 1 - conj(c_J)
            = 1 - cr + i ci.
    """
    return 1.0 - np.conj(c_jet)


def test_jet_wake_coefficient_symmetry():
    """
    Check

        P_W(y, c_W) = conj(P_J(y, c_J))
        R_W(y, c_W) = conj(R_J(y, c_J)).
    """

    Mach = 1.4
    c_jet = complex(0.33, 0.04)
    c_wake = transformed_wake_eigenvalue(c_jet)

    y = np.linspace(-6.0, 6.0, 301)

    P_jet, R_jet = coefficients(
        y,
        Mach=Mach,
        c=c_jet,
        base_flow=JET,
    )

    P_wake, R_wake = coefficients(
        y,
        Mach=Mach,
        c=c_wake,
        base_flow=WAKE,
    )

    assert np.allclose(
        P_wake,
        np.conj(P_jet),
        rtol=1.0e-13,
        atol=1.0e-13,
    )

    assert np.allclose(
        R_wake,
        np.conj(R_jet),
        rtol=1.0e-13,
        atol=1.0e-13,
    )


def test_jet_wake_far_field_symmetry():
    """
    Check the admissible far-field Riccati roots.
    """

    cases = (
        (1.0, 0.08, complex(0.20, 0.03)),
        (1.4, 0.18, complex(0.33, 0.04)),
        (1.8, 0.25, complex(0.50, 0.01)),
    )

    for Mach, alpha, c_jet in cases:

        c_wake = transformed_wake_eigenvalue(c_jet)

        for side in ("left", "right"):

            gamma_jet = asymptotic_gamma(
                side=side,
                Mach=Mach,
                alpha=alpha,
                c=c_jet,
                base_flow=JET,
            )

            gamma_wake = asymptotic_gamma(
                side=side,
                Mach=Mach,
                alpha=alpha,
                c=c_wake,
                base_flow=WAKE,
            )

            assert np.isclose(
                gamma_wake,
                np.conj(gamma_jet),
                rtol=1.0e-13,
                atol=1.0e-13,
            )


def test_jet_wake_fixed_c_matching_symmetry():
    """
    Check the full numerical Riccati integration.

    Expected mapping:

        Delta kappa_W =  Delta kappa_J
        Delta q_W     = -Delta q_J
        |F_W|         = |F_J|
    """

    cases = (
        (1.0, 0.08, complex(0.20, 0.03)),
        (1.4, 0.18, complex(0.33, 0.04)),
        (1.8, 0.25, complex(0.50, 0.01)),
    )

    settings = DEFAULT_FALLBACKS[0]

    for Mach, alpha, c_jet in cases:

        c_wake = transformed_wake_eigenvalue(c_jet)

        jet = matching_residual(
            Mach=Mach,
            alpha=alpha,
            c=c_jet,
            base_flow=JET,
            settings=settings,
            method="DOP853",
        )

        wake = matching_residual(
            Mach=Mach,
            alpha=alpha,
            c=c_wake,
            base_flow=WAKE,
            settings=settings,
            method="DOP853",
        )

        assert np.isclose(
            wake["delta_kappa"],
            jet["delta_kappa"],
            rtol=1.0e-9,
            atol=1.0e-11,
        )

        assert np.isclose(
            wake["delta_q"],
            -jet["delta_q"],
            rtol=1.0e-9,
            atol=1.0e-11,
        )

        assert np.isclose(
            wake["residual_norm"],
            jet["residual_norm"],
            rtol=1.0e-9,
            atol=1.0e-11,
        )
