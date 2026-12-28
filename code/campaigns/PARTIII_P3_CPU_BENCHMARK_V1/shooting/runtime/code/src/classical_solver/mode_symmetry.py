from __future__ import annotations

import numpy as np
import pandas as pd


def _interp_complex(
    x_new: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    return (
        np.interp(x_new, x, z.real)
        + 1j * np.interp(x_new, x, z.imag)
    )


def classify_pressure_parity_from_center(
    frame: pd.DataFrame,
) -> dict[str, float | str]:
    """
    Classify pressure parity using the exact center conditions associated
    with an even base flow:

        even pressure : p'(0) = 0
        odd pressure  : p(0)  = 0

    This diagnostic is preferred over a direct comparison of p(-y) and p(y)
    when the Riccati reconstruction crosses a pressure node, because
    gamma = p'/p is singular at such a node.
    """

    y = frame["y"].to_numpy(float)

    pressure = (
        frame["p_real"].to_numpy(float)
        + 1j * frame["p_imag"].to_numpy(float)
    )

    pressure_prime = (
        frame["pprime_real"].to_numpy(float)
        + 1j * frame["pprime_imag"].to_numpy(float)
    )

    p0 = _interp_complex(
        np.asarray([0.0]),
        y,
        pressure,
    )[0]

    dp0 = _interp_complex(
        np.asarray([0.0]),
        y,
        pressure_prime,
    )[0]

    p_scale = max(
        float(np.max(np.abs(pressure))),
        1.0e-30,
    )

    dp_scale = max(
        float(np.max(np.abs(pressure_prime))),
        1.0e-30,
    )

    # Small odd_error means p(0) ~ 0.
    odd_center_error = float(
        abs(p0) / p_scale
    )

    # Small even_error means p'(0) ~ 0.
    even_center_error = float(
        abs(dp0) / dp_scale
    )

    if odd_center_error < even_center_error:
        preferred = "odd"
        best = odd_center_error
        other = even_center_error
    else:
        preferred = "even"
        best = even_center_error
        other = odd_center_error

    separation_ratio = float(
        best / max(other, 1.0e-30)
    )

    return {
        "preferred_parity": preferred,
        "odd_center_error": odd_center_error,
        "even_center_error": even_center_error,
        "separation_ratio": separation_ratio,
        "abs_p_at_center": float(abs(p0)),
        "abs_pprime_at_center": float(abs(dp0)),
        "p_scale": p_scale,
        "pprime_scale": dp_scale,
    }


def symmetrize_mode_from_positive_half(
    frame: pd.DataFrame,
    *,
    parity: str,
) -> pd.DataFrame:
    """
    Reconstruct a symmetry-consistent eigenmode using only y >= 0.

    For an even base flow:

        even : p(-y) = +p(y)
        odd  : p(-y) = -p(y)

    For pressure derivatives:

        even p -> p' odd
        odd  p -> p' even

    This avoids transporting the Riccati phase through a zero of p.
    """

    if parity not in ("even", "odd"):
        raise ValueError(
            f"Unknown parity: {parity}"
        )

    raw = frame.sort_values(
        "y"
    ).reset_index(drop=True)

    y = raw["y"].to_numpy(float)

    pressure = (
        raw["p_real"].to_numpy(float)
        + 1j * raw["p_imag"].to_numpy(float)
    )

    pressure_prime = (
        raw["pprime_real"].to_numpy(float)
        + 1j * raw["pprime_imag"].to_numpy(float)
    )

    # Positive half-domain.
    positive = y >= -1.0e-13

    y_pos = y[positive]
    p_pos = pressure[positive]
    dp_pos = pressure_prime[positive]

    # Ensure there is an exact y=0 point.
    if (
        y_pos.size == 0
        or abs(y_pos[0]) > 1.0e-12
    ):
        p0 = _interp_complex(
            np.asarray([0.0]),
            y,
            pressure,
        )[0]

        dp0 = _interp_complex(
            np.asarray([0.0]),
            y,
            pressure_prime,
        )[0]

        y_pos = np.concatenate(
            [[0.0], y_pos]
        )

        p_pos = np.concatenate(
            [[p0], p_pos]
        )

        dp_pos = np.concatenate(
            [[dp0], dp_pos]
        )

    else:
        y_pos[0] = 0.0

    if parity == "odd":
        # Exact odd center condition.
        p_pos[0] = 0.0 + 0.0j
        pressure_sign = -1.0
        derivative_sign = +1.0

    else:
        # Exact even center condition.
        dp_pos[0] = 0.0 + 0.0j
        pressure_sign = +1.0
        derivative_sign = -1.0

    # Reflect all strictly positive points.
    y_neg = -y_pos[1:][::-1]

    p_neg = (
        pressure_sign
        * p_pos[1:][::-1]
    )

    dp_neg = (
        derivative_sign
        * dp_pos[1:][::-1]
    )

    y_sym = np.concatenate(
        [
            y_neg,
            y_pos,
        ]
    )

    p_sym = np.concatenate(
        [
            p_neg,
            p_pos,
        ]
    )

    dp_sym = np.concatenate(
        [
            dp_neg,
            dp_pos,
        ]
    )

    modulus = np.abs(
        p_sym
    )

    normalization = max(
        float(np.max(modulus)),
        1.0e-30,
    )

    p_sym = (
        p_sym / normalization
    )

    dp_sym = (
        dp_sym / normalization
    )

    modulus = np.abs(
        p_sym
    )

    return pd.DataFrame(
        {
            "y": y_sym,
            "p_real": p_sym.real,
            "p_imag": p_sym.imag,
            "modulus": modulus,
            "pprime_real": dp_sym.real,
            "pprime_imag": dp_sym.imag,
            "parity": parity,
        }
    )


__all__ = [
    "classify_pressure_parity_from_center",
    "symmetrize_mode_from_positive_half",
]
