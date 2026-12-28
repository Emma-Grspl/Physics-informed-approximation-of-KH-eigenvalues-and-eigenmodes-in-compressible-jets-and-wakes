from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from scipy.integrate import (
    cumulative_trapezoid,
    solve_ivp,
)

from classical_solver.riccati_shooting import (
    BaseFlowProtocol,
    SolverSettings,
    asymptotic_gamma,
    coefficients,
)


# =============================================================================
# Riccati + modulus system
# =============================================================================


def rhs_kappa_q_modulus(
    y: float,
    state: np.ndarray,
    *,
    Mach: float,
    alpha: float,
    c: complex,
    base_flow: BaseFlowProtocol,
) -> np.ndarray:
    """
    Integrate

        gamma = kappa + i q = p'/p

    together with the pressure modulus A = |p|:

        A' = kappa A.
    """

    kappa, q, modulus = state

    P, R = coefficients(
        y,
        Mach=Mach,
        c=c,
        base_flow=base_flow,
    )

    Pr = float(np.real(P))
    Pi = float(np.imag(P))

    Rr = float(np.real(R))
    Ri = float(np.imag(R))

    dkappa = (
        -kappa**2
        + q**2
        - Pr * kappa
        + Pi * q
        + alpha**2 * Rr
    )

    dq = (
        -2.0 * kappa * q
        - Pi * kappa
        - Pr * q
        + alpha**2 * Ri
    )

    dmodulus = (
        kappa * modulus
    )

    return np.asarray(
        [
            dkappa,
            dq,
            dmodulus,
        ],
        dtype=float,
    )


# =============================================================================
# Integration grid
# =============================================================================


def make_eval_grid(
    start: float,
    stop: float,
    dy: float,
) -> np.ndarray:

    n = (
        int(
            round(
                abs(stop - start)
                / dy
            )
        )
        + 1
    )

    return np.linspace(
        start,
        stop,
        max(n, 2),
        dtype=float,
    )


# =============================================================================
# One branch
# =============================================================================


def integrate_branch(
    *,
    side: str,
    Mach: float,
    alpha: float,
    c: complex,
    settings: SolverSettings,
    output_dy: float,
    method: str,
    base_flow: BaseFlowProtocol,
) -> dict[str, Any]:

    if side == "left":

        start = -settings.extent
        stop = settings.matching_y

    elif side == "right":

        start = settings.extent
        stop = settings.matching_y

    else:

        raise ValueError(
            f"Unknown side: {side}"
        )

    gamma0 = asymptotic_gamma(
        side=side,
        Mach=Mach,
        alpha=alpha,
        c=c,
        base_flow=base_flow,
    )

    initial = np.asarray(
        [
            gamma0.real,
            gamma0.imag,
            1.0,
        ],
        dtype=float,
    )

    t_eval = make_eval_grid(
        start,
        stop,
        output_dy,
    )

    solution = solve_ivp(
        lambda y, z: rhs_kappa_q_modulus(
            y,
            z,
            Mach=Mach,
            alpha=alpha,
            c=c,
            base_flow=base_flow,
        ),
        (
            start,
            stop,
        ),
        initial,
        method=method,
        t_eval=t_eval,
        rtol=settings.rtol,
        atol=settings.atol,
        max_step=settings.max_step,
    )

    if not solution.success:

        raise RuntimeError(
            f"{side} integration failed: "
            f"{solution.message}"
        )

    if not np.all(
        np.isfinite(solution.t)
    ):

        raise RuntimeError(
            f"{side} integration produced "
            f"non-finite coordinates."
        )

    if not np.all(
        np.isfinite(solution.y)
    ):

        raise RuntimeError(
            f"{side} integration produced "
            f"non-finite states."
        )

    return {
        "side": side,
        "gamma0": gamma0,

        "y": np.asarray(
            solution.t,
            dtype=float,
        ),

        "kappa": np.asarray(
            solution.y[0],
            dtype=float,
        ),

        "q": np.asarray(
            solution.y[1],
            dtype=float,
        ),

        "modulus": np.asarray(
            solution.y[2],
            dtype=float,
        ),

        "nfev": int(
            solution.nfev
        ),

        "njev": int(
            solution.njev
        ),

        "nlu": int(
            solution.nlu
        ),
    }


# =============================================================================
# Reconstruct complex pressure eigenmode
# =============================================================================


def reconstruct_mode(
    left: dict[str, Any],
    right: dict[str, Any],
) -> tuple[
    pd.DataFrame,
    dict[str, float],
]:

    y_left = left["y"]

    k_left = left["kappa"]
    q_left = left["q"]
    a_left = left["modulus"]

    # Right branch was integrated from +L down to the matching point.
    y_right = right["y"][::-1]
    k_right = right["kappa"][::-1]
    q_right = right["q"][::-1]
    a_right = right["modulus"][::-1]

    delta_kappa = float(
        k_left[-1]
        - k_right[0]
    )

    delta_q = float(
        q_left[-1]
        - q_right[0]
    )

    if (
        not np.isfinite(a_right[0])
        or abs(a_right[0]) < 1.0e-300
    ):

        raise RuntimeError(
            "Right modulus cannot be rescaled "
            "at the matching point."
        )

    # Enforce pressure-amplitude continuity at the matching point.
    amplitude_scale_right = float(
        a_left[-1]
        / a_right[0]
    )

    a_right = (
        amplitude_scale_right
        * a_right
    )

    # -------------------------------------------------------------------------
    # Reconstruct phase from q = phi'
    #
    # Global phase is arbitrary. We impose phi(y_match)=0.
    # -------------------------------------------------------------------------

    phi_left = cumulative_trapezoid(
        q_left,
        y_left,
        initial=0.0,
    )

    phi_left = (
        phi_left
        - phi_left[-1]
    )

    phi_right = cumulative_trapezoid(
        q_right,
        y_right,
        initial=0.0,
    )

    # Avoid duplication of matching point.
    y = np.concatenate(
        [
            y_left,
            y_right[1:],
        ]
    )

    kappa = np.concatenate(
        [
            k_left,
            k_right[1:],
        ]
    )

    q = np.concatenate(
        [
            q_left,
            q_right[1:],
        ]
    )

    modulus_raw = np.concatenate(
        [
            a_left,
            a_right[1:],
        ]
    )

    phi = np.concatenate(
        [
            phi_left,
            phi_right[1:],
        ]
    )

    branch = np.concatenate(
        [
            np.full(
                y_left.size,
                "left",
                dtype=object,
            ),
            np.full(
                y_right.size - 1,
                "right",
                dtype=object,
            ),
        ]
    )

    if np.any(
        modulus_raw <= 0.0
    ):

        minimum = float(
            np.min(
                modulus_raw
            )
        )

        raise RuntimeError(
            "The directly integrated modulus "
            "became non-positive "
            f"(min={minimum:.3e})."
        )

    normalization = float(
        np.max(
            modulus_raw
        )
    )

    if (
        not np.isfinite(normalization)
        or normalization <= 0.0
    ):

        raise RuntimeError(
            "Invalid global modulus normalization."
        )

    modulus = (
        modulus_raw
        / normalization
    )

    pressure = (
        modulus
        * np.exp(
            1j * phi
        )
    )

    gamma = (
        kappa
        + 1j * q
    )

    pressure_prime = (
        gamma
        * pressure
    )

    frame = pd.DataFrame(
        {
            "y": y,
            "branch": branch,

            "kappa": kappa,
            "q": q,

            "modulus_raw": modulus_raw,
            "modulus": modulus,

            "phi": phi,

            "p_real": pressure.real,
            "p_imag": pressure.imag,

            "pprime_real": (
                pressure_prime.real
            ),

            "pprime_imag": (
                pressure_prime.imag
            ),
        }
    )

    diagnostics = {
        "delta_kappa_at_match": delta_kappa,

        "delta_q_at_match": delta_q,

        "complex_gamma_mismatch_at_match": float(
            np.hypot(
                delta_kappa,
                delta_q,
            )
        ),

        "amplitude_scale_right": (
            amplitude_scale_right
        ),

        "global_modulus_normalization": (
            normalization
        ),
    }

    return (
        frame,
        diagnostics,
    )


# =============================================================================
# Parity diagnostics
# =============================================================================


def _interp_complex(
    x_new: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:

    return (
        np.interp(
            x_new,
            x,
            z.real,
        )
        + 1j
        * np.interp(
            x_new,
            x,
            z.imag,
        )
    )


def parity_diagnostics(
    frame: pd.DataFrame,
    *,
    core_y: float = 10.0,
    n_samples: int = 2001,
) -> dict[str, float | str]:
    """
    Quantify whether the reconstructed pressure mode satisfies

        p(-y) = +p(y)   even

    or

        p(-y) = -p(y)   odd.

    Errors are computed on a symmetric grid.

    For an exact even mode:
        even_error -> 0.

    For an exact odd mode:
        odd_error -> 0.
    """

    y = frame["y"].to_numpy(
        dtype=float
    )

    pressure = (
        frame["p_real"].to_numpy(
            dtype=float
        )
        + 1j
        * frame["p_imag"].to_numpy(
            dtype=float
        )
    )

    if np.any(
        np.diff(y) <= 0.0
    ):

        raise RuntimeError(
            "Mode grid must be strictly increasing."
        )

    symmetric_extent = min(
        abs(float(y[0])),
        abs(float(y[-1])),
        float(core_y),
    )

    x = np.linspace(
        0.0,
        symmetric_extent,
        n_samples,
        dtype=float,
    )

    p_plus = _interp_complex(
        x,
        y,
        pressure,
    )

    p_minus = _interp_complex(
        -x,
        y,
        pressure,
    )

    norm = float(
        np.sqrt(
            np.sum(
                np.abs(p_plus) ** 2
                + np.abs(p_minus) ** 2
            )
        )
    )

    if (
        not np.isfinite(norm)
        or norm <= 0.0
    ):

        raise RuntimeError(
            "Invalid parity normalization."
        )

    even_error = float(
        np.linalg.norm(
            p_minus
            - p_plus
        )
        / norm
    )

    odd_error = float(
        np.linalg.norm(
            p_minus
            + p_plus
        )
        / norm
    )

    # +1 -> strongly even
    # -1 -> strongly odd
    parity_contrast = float(
        (
            odd_error
            - even_error
        )
        / (
            odd_error
            + even_error
            + 1.0e-30
        )
    )

    if even_error < odd_error:

        preferred = "even"

        separation_ratio = float(
            even_error
            / max(
                odd_error,
                1.0e-30,
            )
        )

    else:

        preferred = "odd"

        separation_ratio = float(
            odd_error
            / max(
                even_error,
                1.0e-30,
            )
        )

    # -------------------------------------------------------------------------
    # Center diagnostics
    #
    # even pressure -> p'(0) = 0
    # odd pressure  -> p(0)  = 0
    # -------------------------------------------------------------------------

    pprime = (
        frame["pprime_real"].to_numpy(
            dtype=float
        )
        + 1j
        * frame["pprime_imag"].to_numpy(
            dtype=float
        )
    )

    p0 = _interp_complex(
        np.asarray([0.0]),
        y,
        pressure,
    )[0]

    pprime0 = _interp_complex(
        np.asarray([0.0]),
        y,
        pprime,
    )[0]

    return {
        "preferred_parity": preferred,

        "even_error": even_error,
        "odd_error": odd_error,

        "parity_contrast": (
            parity_contrast
        ),

        "separation_ratio": (
            separation_ratio
        ),

        "parity_core_y": float(
            symmetric_extent
        ),

        "abs_p_at_center": float(
            abs(p0)
        ),

        "abs_pprime_at_center": float(
            abs(pprime0)
        ),
    }


__all__ = [
    "rhs_kappa_q_modulus",
    "make_eval_grid",
    "integrate_branch",
    "reconstruct_mode",
    "parity_diagnostics",
]
