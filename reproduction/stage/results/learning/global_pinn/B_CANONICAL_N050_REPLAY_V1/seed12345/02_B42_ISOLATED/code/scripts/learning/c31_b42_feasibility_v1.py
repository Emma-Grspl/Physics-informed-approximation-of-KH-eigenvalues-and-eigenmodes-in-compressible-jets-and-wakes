#!/usr/bin/env python3

"""Bounded global feasibility refinement.

42 paired anchors exclusively.
No external spectral labels.
No physics gradients.
Preserve all historical artifacts.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import sys

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(ROOT))

SCRIPT = ROOT / (
    "code/scripts/learning/"
    "c31_b42_strict_joint_v1.py"
)

spec = importlib.util.spec_from_file_location(
    "b42_strict", str(SCRIPT)
)

J = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = J
spec.loader.exec_module(J)

BASE = ROOT / "results/learning/global_pinn"

PREV = BASE / "C31_B42_LBFGS_CAPACITY_V1"

OUT = BASE / "C31_B42_FEASIBILITY_V1"

PARENTS = {
    "FROM_STANDARD": ("LBFGS_STANDARD", 22),
    "FROM_THRESHOLD": ("LBFGS_THRESHOLD", 30),
}

BUDGET = {
    "spectral": 42,
    "modal": 42,
    "unique_coordinates": 42,
    "spectral_only": 0,
}

SEED = 34567

SPEC_TARGET = 0.018
MODE_TARGET = 0.045
POS_SCALE = 1e-4
TAU = 0.10


def need(ok, msg):

    if not bool(ok):
        raise RuntimeError("B42_FEAS_STOP: " + msg)


def sha(p):

    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()


def json_new(path, record):

    with Path(path).open("x") as f:

        json.dump(
            record, f,
            indent=2, allow_nan=False
        )

        f.write("\n")


def get_parent(variant):

    source, outer = PARENTS[variant]

    directory = PREV / source

    manifest = json.loads(
        (directory / "RUN_MANIFEST.json").read_text()
    )

    need(
        manifest["status"]
        == "LBFGS_DIAGNOSTIC_COMPLETE",
        "incomplete parent campaign",
    )

    need(manifest["supervision"] == BUDGET,
         "parent supervision mismatch")

    need(
        manifest["original_B34_sha256"] == J.PARENT_SHA,
        "parent ancestry mismatch"
    )

    need(
        manifest["paired_release_sha256"] == J.DATA_SHA,
        "paired release mismatch"
    )

    need(
        manifest["validation_labels_used"] is False
        and manifest["reference_test_labels_used"] is False,
        "forbidden reference labels"
    )

    history = [
        json.loads(line)
        for line in (
            directory / "HISTORY.jsonl"
        ).read_text().splitlines()
        if line.strip()
    ]

    need(
        history == manifest["history"],
        "parent history mismatch"
    )

    matches = [
        r for r in history
        if r["outer"] == outer
    ]

    need(len(matches) == 1,
         "parent checkpoint not unique")

    record = matches[0]

    path = directory / record["checkpoint"]

    need(
        sha(path) == record["checkpoint_sha256"],
        "parent digest mismatch"
    )

    return path, record


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--variant",
        choices=list(PARENTS),
        required=True
    )

    ap.add_argument(
        "--smoke",
        action="store_true"
    )

    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(SEED)

    if not args.smoke:

        need(
            torch.cuda.is_available(),
            "CUDA unavailable"
        )

    device = torch.device(
        "cpu" if args.smoke else "cuda"
    )

    A, C, P, y, gids, X, original = J.load_inputs()

    need(A.shape == (42, 2), "wrong anchor shape")
    need(P.shape == (42, 376), "wrong mode shape")
    need(len(X) == 4201, "physics geometry changed")

    model = J.make_model(original, device)

    parent, parent_record = get_parent(args.variant)

    ck = torch.load(
        parent,
        map_location="cpu",
        weights_only=False
    )

    need(ck["branch"] == "B", "wrong parent branch")
    need(ck["budget"] == 42, "wrong parent budget")
    need(ck["config"] == J.CFG, "wrong model config")

    need(
        ck["original_B34_sha256"] == J.PARENT_SHA,
        "original ancestry mismatch"
    )

    need(
        ck["paired_release_sha256"] == J.DATA_SHA,
        "dataset provenance mismatch"
    )

    need(
        ck["spectral_anchors"]
        == ck["modal_anchors"] == 42,
        "incorrect paired budget"
    )

    need(
        ck["spectral_only_anchors"] == 0,
        "additional spectral anchors forbidden"
    )

    model.load_state_dict(
        ck["model"], strict=True
    )

    del ck

    params = list(model.parameters())

    need(
        sum(p.numel() for p in params) == 189924,
        "parameter count mismatch"
    )

    need(
        all(p.requires_grad for p in params),
        "unexpected frozen parameters"
    )

    fixed_file = J.RUN / (
        "W_A42_steps2000/FIXED_PHYSICS.npz"
    )

    with np.load(
        fixed_file, allow_pickle=False
    ) as z:

        fixed_xy = z["xy"].copy()
        fixed_y = z["y"].copy()

    b34 = json.loads(
        (
            J.RUN
            / "W_A42_steps2000/BASELINE.json"
        ).read_text()
    )

    ma = J.T(A[:, 0:1], device)
    aa = J.T(A[:, 1:2], device)

    cr_ref = J.T(C.real[:, None], device)
    ci_ref = J.T(C.imag[:, None], device)

    pr_ref = J.T(P.real, device)
    pi_ref = J.T(P.imag, device)

    c_norm = (
        cr_ref.square()
        + ci_ref.square()
    ).clamp_min(1e-30)

    p_norm = (
        pr_ref.square()
        + pi_ref.square()
    ).sum(dim=1).clamp_min(1e-30)

    margin = torch.clamp(
        0.5 * ci_ref, max=1e-3
    )

    outdir = OUT / (
        args.variant
        + ("_smoke" if args.smoke else "")
    )

    outdir.mkdir(
        parents=True, exist_ok=False
    )

    baseline, points = J.audit(
        model, A, C, P, y, gids, X,
        fixed_xy, fixed_y, device
    )

    for key in (
        "train_spectral",
        "train_modal",
        "train_positive",
        "train_joint_positive",
    ):

        need(
            baseline[key] == parent_record[key],
            "parent replay mismatch " + key
        )

    json_new(
        outdir / "BASELINE.json",
        baseline
    )

    points.to_csv(
        outdir / "POINTWISE_OUTER000.csv",
        index=False, mode="x"
    )

    print(
        "B42_FEAS_PARENT_PASS",
        args.variant,
        "JOINT_POS",
        baseline["train_joint_positive"],
        "PARENT_SHA", sha(parent),
        flush=True
    )

    optimizer = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=2 if args.smoke else 40,
        max_eval=6 if args.smoke else 60,
        history_size=50,
        tolerance_grad=1e-11,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    calls = 0

    def objective():

        cr, ci = model.eigenvalue(ma, aa)

        pr, pi = J.predict_modes(
            model, ma, aa, y, device
        )

        qc = (
            (
                (cr-cr_ref).square()
                + (ci-ci_ref).square()
            ) / c_norm / SPEC_TARGET**2
        ).reshape(-1)

        qp = (
            (
                (pr-pr_ref).square()
                + (pi-pi_ref).square()
            ).sum(dim=1)
            / p_norm / MODE_TARGET**2
        ).reshape(-1)

        qpos = (
            torch.relu(margin-ci) / POS_SCALE
        ).square().reshape(-1)

        # Penalize violations of the desired margins.
        # All terms depend exclusively on the 42 pairs.

        violations = torch.cat([
            torch.relu(qc-1.0).square(),
            torch.relu(qp-1.0).square(),
            qpos,
        ])

        need(
            violations.numel() == 126,
            "incorrect supervision dimension"
        )

        smooth_max = TAU * (
            torch.logsumexp(
                violations / TAU, dim=0
            )
            - math.log(126)
        )

        return (
            smooth_max
            + 0.10 * violations.mean()
            + 0.02 * (qc.mean()+qp.mean())
        )

    def closure():

        nonlocal calls

        optimizer.zero_grad(
            set_to_none=True
        )

        loss = objective()

        need(
            torch.isfinite(loss).item(),
            "nonfinite feasibility loss"
        )

        loss.backward()

        need(
            all(
                p.grad is not None
                and torch.isfinite(p.grad).all().item()
                for p in params
            ),
            "missing or nonfinite gradient"
        )

        calls += 1

        return loss

    history = []

    n_outer = 1 if args.smoke else 30

    for outer in range(1, n_outer+1):

        model.train()

        optimizer.step(closure)

        with torch.no_grad():

            loss = float(objective().item())

            _, ci_pred = model.eigenvalue(ma, aa)

            margin_deficit = float(
                torch.relu(
                    margin-ci_pred
                ).max().item()
            )

        need(np.isfinite(loss),
             "invalid objective after update")

        result, points = J.audit(
            model, A, C, P, y, gids, X,
            fixed_xy, fixed_y, device
        )

        state = optimizer.state[params[0]]

        result.update({
            "outer": outer,
            "iterations": int(
                state.get("n_iter", 0)
            ),
            "closure_calls": calls,
            "objective": loss,
            "max_positivity_margin_deficit": margin_deficit,
            "all42": (
                result["train_joint_positive"] == 42
            ),
            "margin_pass": (
                result["spectral_max"] < SPEC_TARGET
                and result["modal_direct_max"] < MODE_TARGET
                and margin_deficit == 0.0
            ),
        })

        result["physics_ratio"] = {

            k: (
                result["fixed_physics"][k]
                / max(
                    b34["fixed_physics"][k],
                    1e-30
                )
            )

            for k in ("pde", "robin")
        }

        points.to_csv(
            outdir
            / f"POINTWISE_OUTER{outer:03d}.csv",
            index=False, mode="x"
        )

        cp = outdir / (
            f"checkpoint_outer{outer:03d}.pt"
        )

        with cp.open("xb") as f:

            torch.save({
                "model": model.state_dict(),
                "model_class": "GlobalKHPINN",
                "branch": "B",
                "budget": 42,
                "config": J.CFG,
                "seed": SEED,
                "variant": args.variant,
                "parent_checkpoint": str(
                    parent.relative_to(ROOT)
                ),
                "parent_sha256": sha(parent),
                "original_B34_sha256": J.PARENT_SHA,
                "paired_release_sha256": J.DATA_SHA,
                "spectral_anchors": 42,
                "modal_anchors": 42,
                "spectral_only_anchors": 0,
                "physics_gradient_enabled": False,
                "audit": result,
                "status": "FEASIBILITY_NOT_FINAL_PINN",
            }, f)

        result["checkpoint"] = cp.name

        result["checkpoint_sha256"] = sha(cp)

        history.append(result)

        with (
            outdir / "HISTORY.jsonl"
        ).open("a") as f:

            f.write(
                json.dumps(
                    result, allow_nan=False
                ) + "\n"
            )

        print(
            "B42_FEAS_STEP",
            outer,
            "ITER", result["iterations"],
            "LOSS", loss,
            "SPEC", result["train_spectral"],
            "MODE", result["train_modal"],
            "POS", result["train_positive"],
            "JOINT_POS", result["train_joint_positive"],
            "SPEC_MAX", result["spectral_max"],
            "MODE_MAX", result["modal_max"],
            "MARGIN_DEFICIT", margin_deficit,
            "PHYS_NEG", result["phys_negative"],
            "PDE_RATIO", result["physics_ratio"]["pde"],
            "ROBIN_RATIO", result["physics_ratio"]["robin"],
            flush=True,
        )

        if result["all42"]:

            print(
                "B42_FEAS_ALL42", outer,
                flush=True
            )

        if result["all42"] and result["margin_pass"]:

            print(
                "B42_FEAS_MARGIN_PASS", outer,
                flush=True
            )

            break

    json_new(
        outdir / "RUN_MANIFEST.json",
        {
            "status": (
                "SMOKE_COMPLETE"
                if args.smoke
                else "FEASIBILITY_COMPLETE"
            ),
            "variant": args.variant,
            "trainer_sha256": sha(__file__),
            "parent_checkpoint": str(
                parent.relative_to(ROOT)
            ),
            "parent_sha256": sha(parent),
            "original_B34_sha256": J.PARENT_SHA,
            "paired_release_sha256": J.DATA_SHA,
            "supervision": BUDGET,
            "physics_gradient_enabled": False,
            "validation_labels_used": False,
            "reference_test_labels_used": False,
            "spec_target": SPEC_TARGET,
            "mode_target": MODE_TARGET,
            "positivity_scale": POS_SCALE,
            "history": history,
            "final": history[-1],
        }
    )

    print(
        "B42_FEAS_SMOKE_PASS"
        if args.smoke
        else "B42_FEAS_COMPLETE",
        args.variant,
        flush=True
    )


if __name__ == "__main__":
    main()

