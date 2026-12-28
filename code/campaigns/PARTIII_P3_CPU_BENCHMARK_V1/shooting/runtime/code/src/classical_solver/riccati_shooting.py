from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


# =============================================================================
# Base-flow interface
# =============================================================================


class BaseFlowProtocol(Protocol):
    """
    Minimal interface required by the generic Riccati shooting solver.

    A base flow must provide:
        - U(y)
        - dU(y)
        - U_minus = U(-infinity)
        - U_plus  = U(+infinity)
    """

    name: str

    @property
    def U_minus(self) -> float:
        ...

    @property
    def U_plus(self) -> float:
        ...

    def U(
        self,
        y: float | np.ndarray,
    ) -> float | np.ndarray:
        ...

    def dU(
        self,
        y: float | np.ndarray,
    ) -> float | np.ndarray:
        ...


# =============================================================================
# Numerical settings
# =============================================================================


@dataclass(frozen=True)
class SolverSettings:
    name: str
    extent: float
    matching_y: float
    max_step: float
    rtol: float
    atol: float


# Exact production fallback hierarchy retained from Part II.
DEFAULT_FALLBACKS = (
    SolverSettings(
        "nominal",
        20.0,
        1.0,
        0.50,
        1.0e-9,
        1.0e-11,
    ),
    SolverSettings(
        "strict_L30",
        30.0,
        1.0,
        0.25,
        1.0e-10,
        1.0e-12,
    ),
    SolverSettings(
        "strict_L40",
        40.0,
        1.0,
        0.20,
        1.0e-11,
        1.0e-13,
    ),
    SolverSettings(
        "strict_L30_y0p5",
        30.0,
        0.5,
        0.20,
        1.0e-11,
        1.0e-13,
    ),
    SolverSettings(
        "strict_L30_y1p5",
        30.0,
        1.5,
        0.20,
        1.0e-11,
        1.0e-13,
    ),
)


# =============================================================================
# Physical coefficients
# =============================================================================


def coefficients(
    y: float | np.ndarray,
    *,
    Mach: float,
    c: complex,
    base_flow: BaseFlowProtocol,
) -> tuple[np.ndarray | complex, np.ndarray | complex]:
    """
    Return the coefficients

        P = -2 U' / (U-c)
        R = 1 - M^2 (U-c)^2

    entering the compressible pressure/Riccati equation.
    """

    u = base_flow.U(y)
    up = base_flow.dU(y)

    P = -2.0 * up / (u - c)
    R = 1.0 - Mach**2 * (u - c) ** 2

    return P, R


# =============================================================================
# Far-field admissibility
# =============================================================================


def asymptotic_gamma(
    *,
    side: str,
    Mach: float,
    alpha: float,
    c: complex,
    base_flow: BaseFlowProtocol,
) -> complex:
    """
    Return the admissible far-field Riccati value.

    For a constant far-field velocity U_inf,

        gamma^2 = alpha^2 [1 - M^2 (U_inf-c)^2].

    The sign is selected so that the pressure eigenmode decays away from
    the shear region:

        left  : Re(gamma) >= 0
        right : Re(gamma) <= 0

    with the imaginary part used to resolve the purely oscillatory limit.

    The sign convention exactly reproduces the Part-II implementation
    for the tanh shear layer.
    """

    if side == "left":
        u_inf = float(base_flow.U_minus)
        required_sign = 1.0

    elif side == "right":
        u_inf = float(base_flow.U_plus)
        required_sign = -1.0

    else:
        raise ValueError(f"Unknown side: {side}")

    R_inf = 1.0 - Mach**2 * (u_inf - c) ** 2

    # Keep the exact historical expression/convention.
    root = alpha * np.sqrt(complex(R_inf))

    if required_sign > 0.0:
        if (
            root.real < 0.0
            or (
                abs(root.real) < 1.0e-14
                and root.imag < 0.0
            )
        ):
            root = -root

    else:
        if (
            root.real > 0.0
            or (
                abs(root.real) < 1.0e-14
                and root.imag > 0.0
            )
        ):
            root = -root

    return complex(root)


# =============================================================================
# Riccati equation
# =============================================================================


def gamma_rhs(
    y: float,
    state: np.ndarray,
    *,
    Mach: float,
    alpha: float,
    c: complex,
    base_flow: BaseFlowProtocol,
) -> np.ndarray:
    """
    Real-split Riccati equation.

    gamma = kappa + i q

    gamma' =
        -gamma^2
        - P gamma
        + alpha^2 R
    """

    gamma = complex(
        float(state[0]),
        float(state[1]),
    )

    P, R = coefficients(
        y,
        Mach=Mach,
        c=c,
        base_flow=base_flow,
    )

    derivative = (
        -(gamma * gamma)
        - P * gamma
        + alpha * alpha * R
    )

    return np.asarray(
        [
            derivative.real,
            derivative.imag,
        ],
        dtype=float,
    )


# =============================================================================
# Integration from one far field
# =============================================================================


def endpoint_gamma(
    *,
    side: str,
    Mach: float,
    alpha: float,
    c: complex,
    settings: SolverSettings,
    method: str,
    base_flow: BaseFlowProtocol,
) -> dict[str, Any]:
    """
    Integrate the Riccati equation from one far field to the matching point.
    """

    if side not in ("left", "right"):
        raise ValueError(
            f"Unknown side: {side}"
        )

    start = (
        -settings.extent
        if side == "left"
        else settings.extent
    )

    gamma0 = asymptotic_gamma(
        side=side,
        Mach=Mach,
        alpha=alpha,
        c=c,
        base_flow=base_flow,
    )

    solution = solve_ivp(
        lambda y, state: gamma_rhs(
            y,
            state,
            Mach=Mach,
            alpha=alpha,
            c=c,
            base_flow=base_flow,
        ),
        (
            start,
            settings.matching_y,
        ),
        np.asarray(
            [
                gamma0.real,
                gamma0.imag,
            ],
            dtype=float,
        ),
        method=method,
        t_eval=np.asarray(
            [settings.matching_y],
            dtype=float,
        ),
        max_step=settings.max_step,
        rtol=settings.rtol,
        atol=settings.atol,
    )

    if not solution.success:
        raise RuntimeError(
            f"{side} integration failed: "
            f"{solution.message}"
        )

    endpoint = solution.y[:, -1]

    if not np.all(
        np.isfinite(endpoint)
    ):
        raise RuntimeError(
            f"{side} endpoint is non-finite."
        )

    return {
        "kappa": float(endpoint[0]),
        "q": float(endpoint[1]),
        "nfev": int(solution.nfev),
    }


# =============================================================================
# Direct matching diagnostic
# =============================================================================


def matching_residual(
    *,
    Mach: float,
    alpha: float,
    c: complex,
    base_flow: BaseFlowProtocol,
    settings: SolverSettings = DEFAULT_FALLBACKS[0],
    method: str = "DOP853",
) -> dict[str, float]:
    """
    Evaluate the classical Riccati matching condition at a prescribed c.

    This function does not perform any root optimization.  It is intended
    both as a physical diagnostic and as a strict non-regression test.
    """

    left = endpoint_gamma(
        side="left",
        Mach=Mach,
        alpha=alpha,
        c=c,
        settings=settings,
        method=method,
        base_flow=base_flow,
    )

    right = endpoint_gamma(
        side="right",
        Mach=Mach,
        alpha=alpha,
        c=c,
        settings=settings,
        method=method,
        base_flow=base_flow,
    )

    delta_kappa = (
        left["kappa"]
        - right["kappa"]
    )

    delta_q = (
        left["q"]
        - right["q"]
    )

    norm = float(
        np.hypot(
            delta_kappa,
            delta_q,
        )
    )

    return {
        "delta_kappa": float(
            delta_kappa
        ),
        "delta_q": float(
            delta_q
        ),
        "residual_norm": norm,
        "left_nfev": int(
            left["nfev"]
        ),
        "right_nfev": int(
            right["nfev"]
        ),
    }


# =============================================================================
# Root objective
# =============================================================================


class RootObjective:
    def __init__(
        self,
        *,
        Mach: float,
        alpha: float,
        settings: SolverSettings,
        method: str,
        parameterization: str,
        direct_ci_scale: float,
        base_flow: BaseFlowProtocol,
    ) -> None:
        self.Mach = float(Mach)
        self.alpha = float(alpha)

        self.settings = settings
        self.method = str(method)

        self.parameterization = str(
            parameterization
        )

        self.direct_ci_scale = float(
            direct_ci_scale
        )

        self.base_flow = base_flow

        self.count = 0
        self.integration_failures = 0

    def unpack(
        self,
        vector: np.ndarray,
    ) -> tuple[float, float]:
        cr = float(vector[0])

        if (
            self.parameterization
            == "log_ci"
        ):
            ci = float(
                math.exp(
                    float(vector[1])
                )
            )

        elif (
            self.parameterization
            == "linear_ci"
        ):
            ci = float(
                self.direct_ci_scale
                * float(vector[1])
            )

        else:
            raise ValueError(
                self.parameterization
            )

        return cr, ci

    def __call__(
        self,
        vector: np.ndarray,
    ) -> np.ndarray:
        self.count += 1

        cr, ci = self.unpack(vector)

        if (
            not np.isfinite(cr)
            or not np.isfinite(ci)
            or ci <= 0.0
        ):
            return np.asarray(
                [1.0e3, 1.0e3],
                dtype=float,
            )

        try:
            c = complex(
                cr,
                ci,
            )

            left = endpoint_gamma(
                side="left",
                Mach=self.Mach,
                alpha=self.alpha,
                c=c,
                settings=self.settings,
                method=self.method,
                base_flow=self.base_flow,
            )

            right = endpoint_gamma(
                side="right",
                Mach=self.Mach,
                alpha=self.alpha,
                c=c,
                settings=self.settings,
                method=self.method,
                base_flow=self.base_flow,
            )

            return np.asarray(
                [
                    left["kappa"]
                    - right["kappa"],
                    left["q"]
                    - right["q"],
                ],
                dtype=float,
            )

        except Exception:
            self.integration_failures += 1

            return np.asarray(
                [1.0e3, 1.0e3],
                dtype=float,
            )


# =============================================================================
# ci parameterization
# =============================================================================


def solver_parameterization(
    seed_ci: float,
    config: dict[str, Any],
) -> str:
    """
    Use direct/linear ci close to neutrality and log(ci) elsewhere.
    """

    threshold = float(
        config.get(
            "direct_ci_switch",
            1.0e-3,
        )
    )

    return (
        "linear_ci"
        if seed_ci <= threshold
        else "log_ci"
    )


# =============================================================================
# One local root solve
# =============================================================================


def solve_once(
    *,
    Mach: float,
    alpha: float,
    seed_cr: float,
    seed_ci: float,
    settings: SolverSettings,
    config: dict[str, Any],
    base_flow: BaseFlowProtocol,
    parameterization: str | None = None,
) -> dict[str, Any]:
    """
    Run one bounded least-squares Riccati root search.

    The default numerical parameters reproduce the Part-II production
    implementation.  The only new input is ``base_flow``.
    """

    if seed_ci <= 0.0:
        raise ValueError(
            "seed_ci must be positive."
        )

    method = str(
        config.get(
            "method",
            "DOP853",
        )
    )

    root_tolerance = float(
        config.get(
            "root_tolerance",
            1.0e-8,
        )
    )

    ci_floor = float(
        config.get(
            "ci_floor",
            1.0e-12,
        )
    )

    ci_upper_global = float(
        config.get(
            "ci_upper",
            0.20,
        )
    )

    cr_half_width = float(
        config.get(
            "cr_half_width",
            0.08,
        )
    )

    ci_factor = float(
        config.get(
            "ci_factor",
            100.0,
        )
    )

    max_nfev = int(
        config.get(
            "max_nfev",
            100,
        )
    )

    # Historical Part-II global bounds are retained as defaults.
    # They are now configurable because they are not properties of
    # the generic spectral equation.
    cr_global_lower = float(
        config.get(
            "cr_global_lower",
            -0.2,
        )
    )

    cr_global_upper = float(
        config.get(
            "cr_global_upper",
            1.2,
        )
    )

    if cr_global_upper <= cr_global_lower:
        raise ValueError(
            "cr_global_upper must be "
            "> cr_global_lower."
        )

    parameterization = (
        parameterization
        or solver_parameterization(
            seed_ci,
            config,
        )
    )

    cr_lower = max(
        cr_global_lower,
        seed_cr - cr_half_width,
    )

    cr_upper = min(
        cr_global_upper,
        seed_cr + cr_half_width,
    )

    if cr_upper <= cr_lower:
        raise ValueError(
            "Invalid cr search interval."
        )

    if parameterization == "log_ci":
        ci_lower = max(
            ci_floor,
            seed_ci / ci_factor,
        )

        ci_upper = min(
            ci_upper_global,
            max(
                seed_ci * ci_factor,
                seed_ci + 1.0e-3,
            ),
        )

        if ci_upper <= ci_lower:
            ci_upper = min(
                ci_upper_global,
                ci_lower * 10.0,
            )

        x0 = np.asarray(
            [
                seed_cr,
                math.log(
                    np.clip(
                        seed_ci,
                        ci_lower,
                        ci_upper,
                    )
                ),
            ],
            dtype=float,
        )

        bounds = (
            np.asarray(
                [
                    cr_lower,
                    math.log(ci_lower),
                ],
                dtype=float,
            ),
            np.asarray(
                [
                    cr_upper,
                    math.log(ci_upper),
                ],
                dtype=float,
            ),
        )

        x_scale = np.asarray(
            [
                max(
                    0.02,
                    cr_half_width / 2.0,
                ),
                1.0,
            ],
            dtype=float,
        )

        diff_step = float(
            config.get(
                "log_ci_diff_step",
                1.0e-4,
            )
        )

        direct_scale = 1.0

    elif parameterization == "linear_ci":
        direct_scale = max(
            seed_ci,
            float(
                config.get(
                    "direct_ci_scale_floor",
                    1.0e-4,
                )
            ),
        )

        ci_lower = ci_floor

        ci_upper = min(
            ci_upper_global,
            max(
                seed_ci * ci_factor,
                float(
                    config.get(
                        "direct_ci_switch",
                        1.0e-3,
                    )
                )
                * 5.0,
            ),
        )

        z0 = (
            seed_ci
            / direct_scale
        )

        bounds = (
            np.asarray(
                [
                    cr_lower,
                    ci_lower
                    / direct_scale,
                ],
                dtype=float,
            ),
            np.asarray(
                [
                    cr_upper,
                    ci_upper
                    / direct_scale,
                ],
                dtype=float,
            ),
        )

        x0 = np.asarray(
            [
                seed_cr,
                np.clip(
                    z0,
                    bounds[0][1],
                    bounds[1][1],
                ),
            ],
            dtype=float,
        )

        x_scale = np.asarray(
            [
                max(
                    0.02,
                    cr_half_width / 2.0,
                ),
                1.0,
            ],
            dtype=float,
        )

        diff_step = float(
            config.get(
                "linear_ci_diff_step",
                1.0e-3,
            )
        )

    else:
        raise ValueError(
            f"Unknown parameterization: "
            f"{parameterization}"
        )

    objective = RootObjective(
        Mach=Mach,
        alpha=alpha,
        settings=settings,
        method=method,
        parameterization=parameterization,
        direct_ci_scale=direct_scale,
        base_flow=base_flow,
    )

    result = least_squares(
        objective,
        x0=x0,
        bounds=bounds,
        method="trf",
        jac="3-point",
        diff_step=diff_step,
        x_scale=x_scale,
        xtol=float(
            config.get(
                "optimizer_xtol",
                1.0e-11,
            )
        ),
        ftol=float(
            config.get(
                "optimizer_ftol",
                1.0e-11,
            )
        ),
        gtol=float(
            config.get(
                "optimizer_gtol",
                1.0e-11,
            )
        ),
        max_nfev=max_nfev,
        verbose=0,
    )

    residual = objective(
        result.x
    )

    cr, ci = objective.unpack(
        result.x
    )

    norm = float(
        np.linalg.norm(
            residual
        )
    )

    lower_distance = float(
        result.x[1]
        - bounds[0][1]
    )

    upper_distance = float(
        bounds[1][1]
        - result.x[1]
    )

    active_lower = (
        lower_distance
        <= 1.0e-7
        * max(
            1.0,
            abs(bounds[0][1]),
        )
    )

    active_upper = (
        upper_distance
        <= 1.0e-7
        * max(
            1.0,
            abs(bounds[1][1]),
        )
    )

    accepted = bool(
        np.isfinite(norm)
        and norm <= root_tolerance
        and ci > ci_floor
        and not active_lower
        and not active_upper
    )

    return {
        "Mach": float(Mach),
        "alpha": float(alpha),
        "cr": float(cr),
        "ci": float(ci),
        "omega_i": float(
            alpha * ci
        ),
        "delta_kappa": float(
            residual[0]
        ),
        "delta_q": float(
            residual[1]
        ),
        "residual_norm": norm,
        "accepted": accepted,
        "parameterization": (
            parameterization
        ),
        "settings_name": (
            settings.name
        ),
        "spectral_extent": (
            settings.extent
        ),
        "matching_y": (
            settings.matching_y
        ),
        "max_step": (
            settings.max_step
        ),
        "rtol": settings.rtol,
        "atol": settings.atol,
        "optimizer_success": bool(
            result.success
        ),
        "optimizer_status": int(
            result.status
        ),
        "optimizer_message": str(
            result.message
        ),
        "optimizer_nfev": int(
            result.nfev
        ),
        "objective_calls": int(
            objective.count
        ),
        "integration_failures": int(
            objective.integration_failures
        ),
        "active_lower_ci": bool(
            active_lower
        ),
        "active_upper_ci": bool(
            active_upper
        ),
        "ci_lower": float(
            ci_lower
        ),
        "ci_upper": float(
            ci_upper
        ),
        "seed_cr": float(
            seed_cr
        ),
        "seed_ci": float(
            seed_ci
        ),
    }


# =============================================================================
# Fallback hierarchy
# =============================================================================


def fallback_settings(
    config: dict[str, Any],
) -> list[SolverSettings]:
    custom = config.get(
        "fallbacks"
    )

    if not custom:
        return list(
            DEFAULT_FALLBACKS
        )

    return [
        SolverSettings(
            str(item["name"]),
            float(item["extent"]),
            float(
                item["matching_y"]
            ),
            float(item["max_step"]),
            float(item["rtol"]),
            float(item["atol"]),
        )
        for item in custom
    ]


def solve_with_fallbacks(
    *,
    Mach: float,
    alpha: float,
    seed_cr: float,
    seed_ci: float,
    config: dict[str, Any],
    base_flow: BaseFlowProtocol,
) -> tuple[
    dict[str, Any] | None,
    list[dict[str, Any]],
]:
    """
    Apply the same fallback hierarchy as the Part-II production solver.

    The first accepted root is returned.
    """

    attempts: list[
        dict[str, Any]
    ] = []

    preferred = (
        solver_parameterization(
            seed_ci,
            config,
        )
    )

    parameterizations = [
        preferred
    ]

    if (
        preferred == "log_ci"
        and seed_ci
        <= 5.0
        * float(
            config.get(
                "direct_ci_switch",
                1.0e-3,
            )
        )
    ):
        parameterizations.append(
            "linear_ci"
        )

    for settings in fallback_settings(
        config
    ):
        for parameterization in (
            parameterizations
        ):
            result = solve_once(
                Mach=Mach,
                alpha=alpha,
                seed_cr=seed_cr,
                seed_ci=seed_ci,
                settings=settings,
                config=config,
                parameterization=(
                    parameterization
                ),
                base_flow=base_flow,
            )

            attempts.append(
                result
            )

            if result["accepted"]:
                return (
                    result,
                    attempts,
                )

    return None, attempts


__all__ = [
    "BaseFlowProtocol",
    "SolverSettings",
    "DEFAULT_FALLBACKS",
    "coefficients",
    "asymptotic_gamma",
    "gamma_rhs",
    "endpoint_gamma",
    "matching_residual",
    "RootObjective",
    "solver_parameterization",
    "solve_once",
    "fallback_settings",
    "solve_with_fallbacks",
]
