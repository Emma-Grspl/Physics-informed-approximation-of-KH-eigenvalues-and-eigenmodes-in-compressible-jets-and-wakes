#!/usr/bin/env python3

"""Targeted refinement of B42 candidates 4, 5, 6, 7.

Preserves V1, candidate coordinates and numerical thresholds.
No PINN inference or training.
"""

import argparse
import importlib.util
import json
import math
import sys
import traceback

from pathlib import Path
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parents[3]

V1_PATH = ROOT / (
    "code/scripts/classical/"
    "c31_b42_classical_anchors_v1.py"
)

spec = importlib.util.spec_from_file_location(
    "b42_classical_v1", str(V1_PATH)
)

V1 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = V1
spec.loader.exec_module(V1)

OLD = V1.OUT

OUT = ROOT / (
    "results/classical/"
    "C31_B42_CLASSICAL_REFINEMENT_V2"
)

IDS = (4, 5, 6, 7)

SETTINGS = {
    "L40": V1.SolverSettings(
        "B42_V2_L40",
        40.0, 1.0, 0.1, 2e-13, 2e-15
    ),
    "L60": V1.SolverSettings(
        "B42_V2_L60_Y0p5",
        60.0, 0.5, 0.1, 2e-13, 2e-15
    ),
}

MODAL15 = V1.SolverSettings(
    "B42_V2_MODAL_L15",
    15.0, 1.0, 0.1, 2e-13, 2e-15
)

THRESHOLDS = dict(V1.THRESHOLDS)

CR_SCALE = 1e-4
RESIDUAL_SCALE = 1e-5
FD_STEP = 2e-4


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)


def read_report(i):

    path = OLD / "diagnostics" / (
        f"B42_B_candidate_{i:02d}.json"
    )

    r = json.loads(path.read_text())

    need(r["candidate_id"] == i,
         "V1 candidate mismatch")

    need(r["candidate_csv_sha256"] == V1.CSV_SHA,
         "V1 candidate provenance mismatch")

    need(r["branch"] == "B",
         "Wrong branch")

    return path, r


def preflight():

    rows, manifest = V1.load_candidates()

    for i in (1, 2, 3, 8):

        jp, r = read_report(i)

        need(
            r["status"] == "VERIFIED_NUMERICAL",
            "Previously accepted reference changed"
        )

        mode = ROOT / r["mode_file"]

        need(
            V1.sha(mode) == r["mode_sha256"],
            "Accepted V1 mode digest mismatch"
        )

        print("PRESERVED_V1_REFERENCE", i)

    for i in IDS:

        jp, r = read_report(i)

        need(r["status"] == "FAILED",
             "Unexpected V1 status")

        roots = [
            t["root"]
            for t in r["trials"]
            if t.get("root") is not None
            and t["root"].get("accepted", False)
            and float(t["root"]["ci"]) > 0
        ]

        need(bool(roots),
             "No usable classical seed")

        print(
            "REFINEMENT_CANDIDATE", i,
            "AVAILABLE_V1_ROOTS", len(roots)
        )

    print("NUMERICAL_SETTINGS", SETTINGS)
    print("MODAL15_SETTINGS", MODAL15)
    print("THRESHOLDS", THRESHOLDS)
    print("B42_REFINEMENT_PREFLIGHT_PASS")


def direct_match(M, a, c, settings):

    d = V1.matching_residual(
        Mach=M,
        alpha=a,
        c=c,
        base_flow=V1.FLOW,
        settings=settings,
        method="DOP853",
    )

    residual = np.asarray([
        d["delta_kappa"],
        d["delta_q"],
    ], dtype=float)

    need(
        np.isfinite(residual).all(),
        "Nonfinite matching residual"
    )

    norm = float(np.linalg.norm(residual))

    need(
        np.isclose(
            norm,
            float(d["residual_norm"]),
            rtol=1e-8,
            atol=1e-14,
        ),
        "Matching norm definition mismatch"
    )

    return residual, d


def polish(M, a, center, start, settings):

    cr0 = center.real
    ci0 = center.imag

    def unpack(x):

        return complex(
            cr0 + CR_SCALE * float(x[0]),
            ci0 * math.exp(float(x[1])),
        )

    calls = 0

    def objective(x):

        nonlocal calls
        calls += 1

        residual, _ = direct_match(
            M, a, unpack(x), settings
        )

        return residual / RESIDUAL_SCALE

    def jacobian(x):

        x = np.asarray(x, dtype=float)

        J = np.empty((2, 2), dtype=float)

        for k in range(2):

            step = np.zeros(2, dtype=float)
            step[k] = FD_STEP

            J[:, k] = (
                objective(x + step)
                - objective(x - step)
            ) / (2 * FD_STEP)

        return J

    fit = least_squares(
        objective,
        x0=np.asarray(start, dtype=float),
        jac=jacobian,
        bounds=(
            [-2.0, -math.log(2.0)],
            [ 2.0,  math.log(2.0)],
        ),
        method="trf",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=40,
    )

    c = unpack(fit.x)

    _, match = direct_match(
        M, a, c, settings
    )

    return c, {
        "optimizer_success": bool(fit.success),
        "optimizer_status": int(fit.status),
        "optimizer_message": str(fit.message),
        "nfev": int(fit.nfev),
        "objective_calls": calls,
        "x_final": fit.x.tolist(),
        "root": {
            "cr": float(c.real),
            "ci": float(c.imag),
            "residual_norm": float(
                match["residual_norm"]
            ),
            "matching": match,
        },
    }


def modal_check(M, a, c):

    # V1 function reused in memory only.
    # Original files and thresholds remain unchanged.

    old15 = V1.SETTINGS
    old40 = V1.VERIFY_SETTINGS

    try:

        V1.SETTINGS = MODAL15
        V1.VERIFY_SETTINGS = SETTINGS["L40"]

        y, p, modal = V1.reconstruct_checked(
            M, a, c
        )

    finally:

        V1.SETTINGS = old15
        V1.VERIFY_SETTINGS = old40

    return y, p, modal


def solve_candidate(i):

    rows, manifest = V1.load_candidates()

    row = next(
        r for r in rows
        if int(r["candidate_id"]) == i
    )

    jp, previous = read_report(i)

    need(
        previous["status"] == "FAILED",
        "Only failed V1 candidates can be refined"
    )

    M = float(row["Mach"])
    a = float(row["alpha"])

    hist = complex(
        float(row["cr_seed"]),
        float(row["ci_seed"])
    )

    need(
        abs(M - float(previous["Mach"])) < 1e-12
        and abs(a - float(previous["alpha"])) < 1e-12,
        "V1 coordinate mismatch"
    )

    candidates = [
        t for t in previous["trials"]
        if t.get("root") is not None
        and t["root"].get("accepted", False)
        and t["root"]["ci"] > 0
    ]

    def previous_score(t):

        ind = t.get("independent") or {}

        return (
            float(ind.get("residual_norm", np.inf)),
            float(t["root"]["residual_norm"])
        )

    chosen = min(candidates, key=previous_score)

    center = complex(
        chosen["root"]["cr"],
        chosen["root"]["ci"],
    )

    report_path = OUT / "diagnostics" / (
        f"B42_B_candidate_{i:02d}.json"
    )

    mode_path = OUT / "modes" / (
        f"B42_B_candidate_{i:02d}.npz"
    )

    need(
        not report_path.exists()
        and not mode_path.exists(),
        "Refusing to overwrite V2 outputs"
    )

    print(
        "B42_V2_START", i, M, a,
        "HISTORICAL", hist,
        "V1_SEED", center,
        flush=True,
    )

    starts = (
        (-0.05, -0.05),
        ( 0.05,  0.05),
    )

    trials = []
    verified = []

    for name, settings in SETTINGS.items():

        for ordinal, start in enumerate(starts):

            trial = {
                "setting": name,
                "start_ordinal": ordinal,
                "start": list(start),
                "verified": False,
            }

            try:

                c, fit = polish(
                    M, a, center, start, settings
                )

                trial["fit"] = fit

                cross = {}

                for key, check_settings in (
                    SETTINGS.items()
                ):

                    _, match = direct_match(
                        M, a, c, check_settings
                    )

                    cross[key] = match

                trial["cross_matching"] = cross

                trial["historical_cr_delta"] = (
                    abs(c.real - hist.real)
                )

                trial["historical_ci_relative_delta"] = (
                    abs(c.imag - hist.imag) / hist.imag
                )

                spectral_tests = {
                    "positive_ci": c.imag > 0,
                    "finite": np.isfinite([
                        c.real, c.imag
                    ]).all(),
                    "own_matching": (
                        fit["root"]["residual_norm"]
                        < THRESHOLDS["root_residual"]
                    ),
                    "L40_cross": (
                        cross["L40"]["residual_norm"]
                        < THRESHOLDS[
                            "independent_residual"
                        ]
                    ),
                    "L60_cross": (
                        cross["L60"]["residual_norm"]
                        < THRESHOLDS[
                            "independent_residual"
                        ]
                    ),
                    "historical_cr": (
                        trial["historical_cr_delta"]
                        < THRESHOLDS[
                            "historical_cr_distance"
                        ]
                    ),
                }

                trial["spectral_tests"] = (
                    spectral_tests
                )

                # Historical ci discrepancy is recorded
                # separately. It cannot be silently waived.

                trial["historical_ci_pass"] = (
                    trial[
                        "historical_ci_relative_delta"
                    ]
                    < THRESHOLDS[
                        "historical_ci_relative_distance"
                    ]
                )

                if all(spectral_tests.values()):

                    y, p, modal = modal_check(
                        M, a, c
                    )

                    trial["modal"] = modal

                    trial["verified"] = bool(
                        all(modal["tests"].values())
                    )

                    if trial["verified"]:

                        verified.append(
                            (trial, c, y, p)
                        )

            except Exception as exc:

                trial["exception"] = repr(exc)

                trial["traceback"] = (
                    traceback.format_exc()[-3000:]
                )

            trials.append(trial)

            print(
                "B42_V2_TRIAL",
                i, name, ordinal,
                "VERIFIED", trial["verified"],
                "ROOT",
                trial.get("fit", {}).get("root"),
                "SPECTRAL",
                trial.get("spectral_tests"),
                "MODAL",
                trial.get("modal", {}).get("tests"),
                "ERROR",
                trial.get("exception"),
                flush=True,
            )

    record = {
        "candidate_id": i,
        "global_index": int(row["global_index"]),
        "branch": "B",
        "Mach": M,
        "alpha": a,
        "candidate_csv_sha256": V1.CSV_SHA,
        "candidate_manifest_sha256": V1.MANIFEST_SHA,
        "source_v1_report_sha256": V1.sha(jp),
        "source_v1_solver_sha256": V1.sha(V1_PATH),
        "solver_sha256": V1.sha(__file__),
        "historical_cr": hist.real,
        "historical_ci": hist.imag,
        "refinement_seed_cr": center.real,
        "refinement_seed_ci": center.imag,
        "thresholds": THRESHOLDS,
        "trials": trials,
        "n_verified_seeds": len(verified),
        "status": "FAILED",
        "training_authorized": False,
    }

    settings_passed = {
        t["setting"]
        for t, _, _, _ in verified
    }

    record["settings_passed"] = sorted(
        settings_passed
    )

    if (
        len(verified) < 2
        or settings_passed != {"L40", "L60"}
    ):

        record["failure"] = (
            "INSUFFICIENT_CROSS_SETTING_CONSENSUS"
        )

        V1.json_new(report_path, record)

        raise RuntimeError(
            record["failure"]
        )

    roots = [
        c for _, c, _, _ in verified
    ]

    spread = max(
        abs(c1 - c2)
        for c1, c2 in combinations(roots, 2)
    )

    ci_spread = max(
        abs(c1.imag - c2.imag)
        / min(c1.imag, c2.imag)
        for c1, c2 in combinations(roots, 2)
    )

    record["max_verified_root_spread"] = spread

    record[
        "max_verified_relative_ci_spread"
    ] = ci_spread

    if not (
        spread < THRESHOLDS["repeat_absolute_c"]
        and ci_spread
        < THRESHOLDS["repeat_relative_ci"]
    ):

        record["failure"] = (
            "INCONSISTENT_REFINED_ROOTS"
        )

        V1.json_new(report_path, record)

        raise RuntimeError(
            record["failure"]
        )

    best, c, y, p = min(
        verified,
        key=lambda item: max(
            d["residual_norm"]
            for d in item[0][
                "cross_matching"
            ].values()
        ),
    )

    modal_spread = max(
        float(
            np.linalg.norm(pp - p)
            / np.linalg.norm(p)
        )
        for _, _, _, pp in verified
    )

    record["repeated_mode_relative_L2_max"] = (
        modal_spread
    )

    if modal_spread >= THRESHOLDS["L15_L40_mode"]:

        record["failure"] = (
            "INCONSISTENT_REPEATED_MODES"
        )

        V1.json_new(report_path, record)

        raise RuntimeError(record["failure"])

    historical_ci_pass = all(
        t["historical_ci_pass"]
        for t, _, _, _ in verified
    )

    status = (
        "VERIFIED_NUMERICAL"
        if historical_ci_pass
        else "NUMERICAL_PASS_HISTORY_REVIEW"
    )

    with mode_path.open("xb") as f:

        np.savez_compressed(
            f,
            candidate_id=np.int64(i),
            global_index=np.int64(
                row["global_index"]
            ),
            branch="B",
            Mach=M,
            alpha=a,
            cr=c.real,
            ci=c.imag,
            y=y,
            p_real=p.real,
            p_imag=p.imag,
            certification_status=status,
        )

    record.update({
        "status": status,
        "selected": best,
        "cr": c.real,
        "ci": c.imag,
        "historical_ci_pass": historical_ci_pass,
        "mode_file": str(
            mode_path.relative_to(ROOT)
        ),
        "mode_sha256": V1.sha(mode_path),
    })

    V1.json_new(report_path, record)

    print(
        "B42_V2_RESULT",
        i, status,
        "CR", c.real,
        "CI", c.imag,
        "REPEATS", len(verified),
        "ROOT_SPREAD", spread,
        "CI_REL_SPREAD", ci_spread,
        "HISTORICAL_CI_REL_DELTA",
        best["historical_ci_relative_delta"],
        flush=True,
    )


if __name__ == "__main__":

    ap = argparse.ArgumentParser()

    group = ap.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--preflight", action="store_true"
    )

    group.add_argument(
        "--candidate-id",
        type=int,
        choices=IDS,
    )

    args = ap.parse_args()

    if args.preflight:
        preflight()
    else:
        solve_candidate(args.candidate_id)

