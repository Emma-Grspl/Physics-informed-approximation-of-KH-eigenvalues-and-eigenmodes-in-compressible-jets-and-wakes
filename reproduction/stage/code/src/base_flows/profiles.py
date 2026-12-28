from __future__ import annotations

from dataclasses import dataclass

import numpy as np


ArrayLike = float | np.ndarray


def _stable_sech2(y: ArrayLike) -> ArrayLike:
    """
    Numerically stable evaluation of sech^2(y).

    This form avoids overflow of cosh(y) for large |y|.
    """
    y_array = np.asarray(y)
    exp_term = np.exp(-2.0 * np.abs(y_array))
    value = 4.0 * exp_term / (1.0 + exp_term) ** 2

    if np.ndim(y_array) == 0:
        return float(value)

    return value


@dataclass(frozen=True)
class TanhShearLayer:
    """
    Canonical hyperbolic-tangent mixing layer.

        U(y) = tanh(y)

    Far fields:
        U(-inf) = -1
        U(+inf) = +1
    """

    name: str = "tanh_shear"

    @staticmethod
    def U(y: ArrayLike) -> ArrayLike:
        return np.tanh(y)

    @staticmethod
    def dU(y: ArrayLike) -> ArrayLike:
        # Keep the exact historical production expression:
        # U' = 1 - tanh^2(y).
        u = np.tanh(y)
        return 1.0 - u * u

    @property
    def U_minus(self) -> float:
        return -1.0

    @property
    def U_plus(self) -> float:
        return 1.0


@dataclass(frozen=True)
class BickleyJet:
    """
    Canonical symmetric Bickley jet.

        U(y) = sech^2(y)

    Far fields:
        U(-inf) = U(+inf) = 0
    """

    name: str = "bickley_jet"

    @staticmethod
    def U(y: ArrayLike) -> ArrayLike:
        return _stable_sech2(y)

    @staticmethod
    def dU(y: ArrayLike) -> ArrayLike:
        s = _stable_sech2(y)
        return -2.0 * s * np.tanh(y)

    @property
    def U_minus(self) -> float:
        return 0.0

    @property
    def U_plus(self) -> float:
        return 0.0


@dataclass(frozen=True)
class BickleyWake:
    """
    Canonical symmetric Bickley wake.

        U(y) = 1 - sech^2(y)

    Far fields:
        U(-inf) = U(+inf) = 1
    """

    name: str = "bickley_wake"

    @staticmethod
    def U(y: ArrayLike) -> ArrayLike:
        return 1.0 - _stable_sech2(y)

    @staticmethod
    def dU(y: ArrayLike) -> ArrayLike:
        s = _stable_sech2(y)
        return 2.0 * s * np.tanh(y)

    @property
    def U_minus(self) -> float:
        return 1.0

    @property
    def U_plus(self) -> float:
        return 1.0
