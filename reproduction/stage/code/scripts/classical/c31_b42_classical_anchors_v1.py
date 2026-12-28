#!/usr/bin/env python3

"""Eight paired spectral/modal anchors for branch B.
No PINN inference, no training, no overwrite.
"""

import argparse
import csv
import hashlib
import inspect
import json
import sys
import traceback

from pathlib import Path
from itertools import combinations

import numpy as np

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code/src"))

from classical_solver.riccati_shooting import (
    solve_with_fallbacks,
    matching_residual,
    SolverSettings,
)

from classical_solver.modal_reconstruction import (
    integrate_branch,
    reconstruct_mode,
)

from classical_solver.mode_symmetry import (
    classify_pressure_parity_from_center,
    symmetrize_mode_from_positive_half,
)

from base_flows.profiles import BickleyJet

from code.scripts.classical.c11a_produce_pressure_modes import (
    canonicalize,
    SETTINGS,
    OUTPUT_DY,
    METHOD,
)


ASSETS = ROOT / "assets/anchors/C31_B42"

CANDIDATES = ASSETS / (
    "C31_B42_CANDIDATES_B_N008_V1.csv"
)

MANIFEST = ASSETS / (
    "C31_B42_CANDIDATES_B_N008_V1_MANIFEST.json"
)

CSV_SHA = (
    "a28402141dbd449275828865b2549863f"
    "a8e93ebd63e5265fe1e72cc9bd6a5ac"
)

MANIFEST_SHA = (
    "00d98e8adb17e5112a6799e031fa59b3c"
    "e083e77c51f80bdef6bb62ec5fc5fb5"
)

OUT = ROOT / (
    "results/classical/"
    "C31_B42_CLASSICAL_8_NEW_ANCHORS_V1"
)

FLOW = BickleyJet()

Y_EXPECTED = np.linspace(-15., 15., 751)

NUM_CONFIG = dict(
    root_tolerance=1e-9,
    ci_upper=0.4,
    cr_global_lower=-0.3,
    cr_global_upper=1.3,
    cr_half_width=0.075,
    ci_factor=30,
    max_nfev=100,
    method="DOP853",
)

VERIFY_SETTINGS = SolverSettings(
    "B42_independent_L40",
    40.0,
    1.0,
    0.2,
    1e-11,
    1e-13,
)

THRESHOLDS = {
    "root_residual": 1e-8,
    "independent_residual": 1e-6,
    "modal_matching": 1e-7,
    "raw_even_center": 2e-2,
    "canonical_parity": 1e-8,
    "canonical_center": 1e-8,
    "phase_imag": 1e-9,
    "repeat_absolute_c": 1e-6,
    "repeat_relative_ci": 1e-2,
    "L15_L40_mode": 1e-3,
    "historical_cr_distance": 1e-3,
    "historical_ci_relative_distance": 5e-2,
}


def need(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def native(v):

    if isinstance(v, np.generic):
        return native(v.item())

    if isinstance(v, np.ndarray):
        return native(v.tolist())

    if isinstance(v, dict):
        return {str(k): native(x) for k, x in v.items()}

    if isinstance(v, (list, tuple)):
        return [native(x) for x in v]

    if isinstance(v, complex):
        return {
            "real": native(v.real),
            "imag": native(v.imag),
        }

    if isinstance(v, float) and not np.isfinite(v):
        return None

    return v


def json_new(path, doc):

    payload = json.dumps(
        native(doc),
        indent=2,
        allow_nan=False,
    )

    with Path(path).open("x") as f:
        f.write(payload + "\n")


def load_candidates():

    need(sha(CANDIDATES) == CSV_SHA,
         "Candidate CSV changed")

    need(sha(MANIFEST) == MANIFEST_SHA,
         "Candidate manifest changed")

    m = json.loads(MANIFEST.read_text())

    need(m["branch"] == "B", "Invalid branch")
    need(m["n_new_candidates"] == 8, "Invalid budget")
    need(m["target_paired_anchor_budget"] == 42,
         "Invalid target budget")
    need(m["target_spectral_only_anchors"] == 0,
         "Spectral-only supervision forbidden")

    with CANDIDATES.open(newline="") as f:
        rows = list(csv.DictReader(f))

    need(len(rows) == 8, "Expected eight candidates")

    need(
        {int(r["candidate_id"]) for r in rows}
        == set(range(1, 9)),
        "Unexpected candidate IDs",
    )

    need(
        len({
            (float(r["Mach"]), float(r["alpha"]))
            for r in rows
        }) == 8,
        "Duplicate coordinates",
    )

    for r in rows:

        need(r["branch"] == "B", "Invalid candidate branch")
        need(r["required_parity"] == "even",
             "Invalid candidate parity")

        vals = [
            float(r[k]) for k in (
                "Mach", "alpha", "cr_seed", "ci_seed"
            )
        ]

        need(np.isfinite(vals).all(), "Nonfinite candidate")
        need(vals[1] > 0 and vals[3] > 0,
             "Invalid alpha or ci")

    return rows, m


def reconstruct_raw(M, a, c, settings):

    kw = dict(
        Mach=M,
        alpha=a,
        c=c,
        settings=settings,
        output_dy=OUTPUT_DY,
        method=METHOD,
        base_flow=FLOW,
    )

    left = integrate_branch(side="left", **kw)
    right = integrate_branch(side="right", **kw)

    raw, matching = reconstruct_mode(left, right)

    parity = classify_pressure_parity_from_center(raw)

    diag = {
        **matching,
        **{f"raw_{k}": v for k, v in parity.items()},
    }

    return raw, diag


def gauge(y, p):

    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=np.complex128)

    need(np.isfinite(y).all(), "Nonfinite y grid")
    need(np.isfinite(p).all(), "Nonfinite pressure")
    need(y.ndim == p.ndim == 1, "Invalid mode dimension")
    need(y.shape == p.shape, "Mode/grid mismatch")
    need(np.all(np.diff(y) > 0), "Unordered y grid")
    need(y[0] <= 1.0 <= y[-1], "Gauge outside grid")

    p1 = np.interp(1.0, y, p)

    need(abs(p1) > 1e-12, "Invalid p(1) gauge")

    return p / p1


def reconstruct_checked(M, a, c):

    raw15, d15 = reconstruct_raw(M, a, c, SETTINGS)

    need(
        d15["raw_preferred_parity"] == "even",
        "L15 raw pressure parity is not even",
    )

    need(
        d15["raw_even_center_error"]
        < THRESHOLDS["raw_even_center"],
        "L15 raw center condition failed",
    )

    canon = canonicalize(
        symmetrize_mode_from_positive_half(
            raw15, parity="even"
        ),
        "even",
    )

    for key in (
        "parity_error",
        "center_condition_error",
        "boundary_amplitude",
        "phase_anchor_imag_abs",
        "phase_anchor_real",
        "max_abs_p",
        "precanonical_scale",
    ):
        d15[key] = float(canon[key])

    y = np.asarray(canon["y"], dtype=float)

    need(y.shape == (751,), "Wrong L15 modal grid")

    need(
        np.allclose(
            y, Y_EXPECTED, rtol=0, atol=1e-10
        ),
        "Wrong L15 modal coordinates",
    )

    p = gauge(y, canon["p"])

    # Independent numerical reconstruction at L40.
    raw40, d40 = reconstruct_raw(
        M, a, c, VERIFY_SETTINGS
    )

    raw40 = raw40.sort_values("y")

    y40 = raw40["y"].to_numpy(float)

    p40 = gauge(
        y40,
        raw40["p_real"].to_numpy(float)
        + 1j * raw40["p_imag"].to_numpy(float),
    )

    need(
        y40[0] <= -15.0 and y40[-1] >= 15.0,
        "L40 reconstruction has insufficient support",
    )

    p40_common = np.interp(y, y40, p40)

    modal_relative = float(
        np.linalg.norm(p40_common - p)
        / np.linalg.norm(p)
    )

    tests = {
        "L15_matching": (
            d15["complex_gamma_mismatch_at_match"]
            < THRESHOLDS["modal_matching"]
        ),
        "L40_matching": (
            d40["complex_gamma_mismatch_at_match"]
            < THRESHOLDS["modal_matching"]
        ),
        "L40_raw_even": (
            d40["raw_preferred_parity"] == "even"
            and d40["raw_even_center_error"]
            < THRESHOLDS["raw_even_center"]
        ),
        "canonical_parity": (
            d15["parity_error"]
            < THRESHOLDS["canonical_parity"]
        ),
        "canonical_center": (
            d15["center_condition_error"]
            < THRESHOLDS["canonical_center"]
        ),
        "canonical_phase": (
            d15["phase_anchor_imag_abs"]
            < THRESHOLDS["phase_imag"]
            and d15["phase_anchor_real"] > 0
        ),
        "L15_L40_agreement": (
            modal_relative < THRESHOLDS["L15_L40_mode"]
        ),
        "finite_mode": bool(np.isfinite(p).all()),
    }

    return y, p, {
        "L15": d15,
        "L40": d40,
        "L15_L40_relative_L2": modal_relative,
        "tests": tests,
    }


def solve_candidate(candidate_id):

    rows, manifest = load_candidates()

    row = next(
        r for r in rows
        if int(r["candidate_id"]) == candidate_id
    )

    M = float(row["Mach"])
    a = float(row["alpha"])

    cr0 = float(row["cr_seed"])
    ci0 = float(row["ci_seed"])

    dest = OUT / "modes" / (
        f"B42_B_candidate_{candidate_id:02d}.npz"
    )

    report = OUT / "diagnostics" / (
        f"B42_B_candidate_{candidate_id:02d}.json"
    )

    need(not dest.exists(), "Mode already exists")
    need(not report.exists(), "Report already exists")

    print(
        "B42_CLASSICAL_START",
        candidate_id, M, a, cr0, ci0,
        flush=True,
    )

    # Deterministic local multistart.
    # No additional classical labels are loaded.
    seeds = [
        (cr0, ci0),
        (cr0 - 1e-4, ci0 * 0.8),
        (cr0 + 1e-4, ci0 * 1.2),
        (cr0 - 5e-4, ci0 * 0.5),
        (cr0 + 5e-4, ci0 * 1.5),
    ]

    trials = []
    accepted = []

    for k, (sr, si) in enumerate(seeds):

        trial = {
            "seed_ordinal": k,
            "seed_cr": sr,
            "seed_ci": si,
            "verified": False,
        }

        try:

            root, attempts = solve_with_fallbacks(
                Mach=M,
                alpha=a,
                seed_cr=sr,
                seed_ci=si,
                config=dict(NUM_CONFIG),
                base_flow=FLOW,
            )

            trial["attempts"] = attempts

            need(root is not None, "No root found")

            trial["root"] = root

            cr = float(root["cr"])
            ci = float(root["ci"])

            need(
                np.isfinite([cr, ci]).all() and ci > 0,
                "Nonphysical root",
            )

            c = complex(cr, ci)

            independent = matching_residual(
                Mach=M,
                alpha=a,
                c=c,
                base_flow=FLOW,
                settings=VERIFY_SETTINGS,
            )

            trial["independent"] = independent

            tests = {
                "solver_accepted": bool(root["accepted"]),
                "root_residual": (
                    root["residual_norm"]
                    < THRESHOLDS["root_residual"]
                ),
                "independent_L40": (
                    independent["residual_norm"]
                    < THRESHOLDS["independent_residual"]
                ),
                "historical_cr_consistency": (
                    abs(cr - cr0)
                    < THRESHOLDS["historical_cr_distance"]
                ),
                "historical_ci_consistency": (
                    abs(ci - ci0) / ci0
                    < THRESHOLDS[
                        "historical_ci_relative_distance"
                    ]
                ),
            }

            trial["spectral_tests"] = tests

            if all(tests.values()):

                y, p, modal = reconstruct_checked(M, a, c)

                trial["modal"] = modal

                trial["verified"] = bool(
                    all(modal["tests"].values())
                )

                if trial["verified"]:

                    accepted.append((trial, y, p))

        except Exception as exc:

            trial["exception"] = repr(exc)

            trial["traceback"] = (
                traceback.format_exc()[-3000:]
            )

        trials.append(trial)

        print(
            "TRIAL",
            candidate_id,
            k,
            "VERIFIED", trial["verified"],
            "ROOT", trial.get("root"),
            "ERROR", trial.get("exception", ""),
            flush=True,
        )

    record = {
        "candidate_id": candidate_id,
        "global_index": int(row["global_index"]),
        "branch": "B",
        "Mach": M,
        "alpha": a,
        "historical_cr": cr0,
        "historical_ci": ci0,
        "candidate_csv_sha256": CSV_SHA,
        "candidate_manifest_sha256": MANIFEST_SHA,
        "solver_sha256": sha(__file__),
        "thresholds": THRESHOLDS,
        "trials": trials,
        "n_verified_seeds": len(accepted),
        "status": "FAILED",
    }

    if len(accepted) < 2:

        record["failure"] = "INSUFFICIENT_REPEAT_ROOTS"

        json_new(report, record)

        raise RuntimeError(
            "Fewer than two verified roots"
        )

    roots = [
        complex(t["root"]["cr"], t["root"]["ci"])
        for t, _, _ in accepted
    ]

    max_abs = max(
        abs(z1 - z2)
        for z1, z2 in combinations(roots, 2)
    )

    max_ci_rel = max(
        abs(z1.imag - z2.imag)
        / min(z1.imag, z2.imag)
        for z1, z2 in combinations(roots, 2)
    )

    record["max_verified_root_spread"] = max_abs

    record["max_verified_relative_ci_spread"] = (
        max_ci_rel
    )

    if not (
        max_abs < THRESHOLDS["repeat_absolute_c"]
        and max_ci_rel < THRESHOLDS["repeat_relative_ci"]
    ):

        record["failure"] = "AMBIGUOUS_REPEATED_ROOTS"

        json_new(report, record)

        raise RuntimeError("Repeated roots disagree")

    best, y, p = min(
        accepted,
        key=lambda x: (
            x[0]["independent"]["residual_norm"],
            x[0]["root"]["residual_norm"],
        ),
    )

    cr = float(best["root"]["cr"])
    ci = float(best["root"]["ci"])

    with dest.open("xb") as f:

        np.savez_compressed(
            f,
            candidate_id=np.int64(candidate_id),
            global_index=np.int64(row["global_index"]),
            branch="B",
            Mach=M,
            alpha=a,
            cr=cr,
            ci=ci,
            y=y,
            p_real=p.real,
            p_imag=p.imag,
        )

    record.update({
        "status": "VERIFIED_NUMERICAL",
        "selected": best,
        "mode_file": str(dest.relative_to(ROOT)),
        "mode_sha256": sha(dest),
    })

    json_new(report, record)

    print(
        "B42_CLASSICAL_VERIFIED",
        candidate_id,
        "CR", cr,
        "CI", ci,
        "REPEATS", len(accepted),
        "ROOT_SPREAD", max_abs,
        "CI_REL_SPREAD", max_ci_rel,
        "MODAL_L15_L40",
        best["modal"]["L15_L40_relative_L2"],
        flush=True,
    )


def preflight():

    rows, manifest = load_candidates()

    print("CANDIDATE_MANIFEST_INTEGRITY_PASS")

    for fn in (
        solve_with_fallbacks,
        matching_residual,
        integrate_branch,
        reconstruct_mode,
        classify_pressure_parity_from_center,
        symmetrize_mode_from_positive_half,
        canonicalize,
    ):

        print(
            "API", fn.__name__,
            inspect.signature(fn),
            inspect.getsourcefile(fn),
        )

    print("C11_MODAL_SETTINGS", SETTINGS)
    print("OUTPUT_DY", OUTPUT_DY)
    print("METHOD", METHOD)
    print("INDEPENDENT_SETTINGS", VERIFY_SETTINGS)
    print("THRESHOLDS", THRESHOLDS)

    for row in rows:

        print(
            "CANDIDATE",
            row["candidate_id"],
            row["Mach"],
            row["alpha"],
            row["cr_seed"],
            row["ci_seed"],
        )

    print("B42_CLASSICAL_PREFLIGHT_PASS")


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
        choices=range(1, 9),
    )

    args = ap.parse_args()

    if args.preflight:
        preflight()
    else:
        solve_candidate(args.candidate_id)

