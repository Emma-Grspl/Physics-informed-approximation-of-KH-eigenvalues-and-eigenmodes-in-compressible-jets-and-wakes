#!/usr/bin/env python3

"""Final deterministic global B42 capacity diagnostic.

42 paired anchors only.
No PDE/Robin gradients.
No external classical labels.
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

PREVIOUS = ROOT / (
    "code/scripts/learning/"
    "c31_b42_strict_joint_v1.py"
)

spec = importlib.util.spec_from_file_location(
    "b42_joint", str(PREVIOUS)
)

J = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = J
spec.loader.exec_module(J)

SUP = ROOT / (
    "results/learning/global_pinn/"
    "C31_B42_SUPERVISED_CURRICULUM_V1"
)

OUT = ROOT / (
    "results/learning/global_pinn/"
    "C31_B42_LBFGS_CAPACITY_V1"
)

VARIANTS = (
    "LBFGS_STANDARD",
    "LBFGS_THRESHOLD",
)

BUDGET = {
    "spectral": 42,
    "modal": 42,
    "unique_coordinates": 42,
    "spectral_only": 0,
}

SEED = 34567
TAU = 0.25


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError("B42_LBFGS_STOP: " + msg)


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


def select_parent():

    histories = {}

    for variant in (
        "SUP_STANDARD",
        "SUP_BALANCED_CI",
    ):

        p = SUP / f"{variant}_steps4000"

        m = json.loads(
            (p / "RUN_MANIFEST.json").read_text()
        )

        need(
            m["status"]
            == "SUPERVISED_DIAGNOSTIC_COMPLETE",
            "incomplete supervised campaign",
        )

        need(m["steps"] == 4000, "wrong steps")
        need(m["supervision"] == BUDGET,
             "supervision mismatch")

        need(
            m["paired_release_sha256"] == J.DATA_SHA,
            "paired release mismatch"
        )

        need(
            m["parent_sha256"] == J.PARENT_SHA,
            "B34 ancestry mismatch"
        )

        need(
            m["physics_gradient_enabled"] is False,
            "unexpected physics gradient"
        )

        need(
            m["validation_labels_used"] is False
            and m["reference_test_labels_used"] is False,
            "forbidden reference labels"
        )

        history = [
            json.loads(line)
            for line in (
                p / "HISTORY.jsonl"
            ).read_text().splitlines()
            if line.strip()
        ]

        need(len(history) > 0, "empty history")

        need(
            history == m["history"],
            "history/manifest mismatch"
        )

        need(history[-1]["step"] == 4000,
             "terminal checkpoint missing")

        for r in history:

            cp = p / r["checkpoint"]

            need(
                sha(cp) == r["checkpoint_sha256"],
                "checkpoint digest mismatch"
            )

            if r["train_joint_positive"] == 42:

                raise RuntimeError(
                    "ALL42_ALREADY_FOUND: "
                    + str(cp)
                )

        best = min(
            history,
            key=lambda r: (
                -r["train_joint_positive"],
                -r["train_spectral"],
                r["spectral_max"],
                r["modal_max"],
            )
        )

        histories[variant] = (p, best)

        print(
            "BEST_SUPERVISED",
            variant,
            "STEP", best["step"],
            "SPEC", best["train_spectral"],
            "MODE", best["train_modal"],
            "POS", best["train_positive"],
            "JOINT_POS",
            best["train_joint_positive"],
            "SHA", best["checkpoint_sha256"],
            flush=True,
        )

    p, best = histories["SUP_STANDARD"]

    cp = p / best["checkpoint"]

    return cp, best


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--variant",
        choices=VARIANTS
    )

    ap.add_argument(
        "--smoke",
        action="store_true"
    )

    ap.add_argument(
        "--select-only",
        action="store_true"
    )

    args = ap.parse_args()

    parent_cp, parent_audit = select_parent()

    print("SELECTED_PARENT", parent_cp)

    if args.select_only:
        print("B42_LBFGS_SELECTION_PASS")
        return

    need(args.variant is not None,
         "variant required")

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

    A, C, P, y, gids, X, original_parent = (
        J.load_inputs()
    )

    need(A.shape == (42, 2),
         "wrong supervised coordinates")

    need(P.shape == (42, 376),
         "wrong modal grid")

    model = J.make_model(
        original_parent, device
    )

    ck = torch.load(
        parent_cp,
        map_location="cpu",
        weights_only=False
    )

    need(ck["branch"] == "B", "wrong branch")
    need(ck["budget"] == 42, "wrong budget")
    need(ck["config"] == J.CFG,
         "architecture configuration mismatch")

    need(
        ck["parent_sha256"] == J.PARENT_SHA,
        "incorrect original parent"
    )

    need(
        ck["paired_release_sha256"] == J.DATA_SHA,
        "dataset mismatch"
    )

    need(ck["spectral_only_anchors"] == 0,
         "forbidden spectral anchors")

    need(
        ck["spectral_anchors"]
        == ck["modal_anchors"] == 42,
        "incorrect paired budget"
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

    need(all(p.requires_grad for p in params),
         "all parameters must be trainable")

    fixed_file = J.RUN / (
        "W_A42_steps2000/FIXED_PHYSICS.npz"
    )

    with np.load(
        fixed_file, allow_pickle=False
    ) as z:

        fixed_xy = z["xy"].copy()
        fixed_y = z["y"].copy()

    b34_audit = json.loads(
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

    mode_norm = (
        pr_ref.square() + pi_ref.square()
    ).sum(dim=1).clamp_min(1e-30)

    c_norm = (
        cr_ref.square() + ci_ref.square()
    ).clamp_min(1e-30)

    margin = torch.clamp(
        0.5 * ci_ref, max=1e-3
    )

    outdir = OUT / (
        args.variant
        + ("_smoke" if args.smoke else "")
    )

    outdir.mkdir(
        parents=True,
        exist_ok=False
    )

    baseline, points = J.audit(
        model, A, C, P, y, gids, X,
        fixed_xy, fixed_y, device
    )

    for k in (
        "train_spectral",
        "train_modal",
        "train_positive",
        "train_joint_positive",
    ):

        need(
            baseline[k] == parent_audit[k],
            "supervised parent replay mismatch: " + k
        )

    json_new(
        outdir / "BASELINE.json",
        baseline
    )

    points.to_csv(
        outdir / "POINTWISE_OUTER000.csv",
        index=False,
        mode="x"
    )

    optimizer = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=2 if args.smoke else 20,
        max_eval=5 if args.smoke else 30,
        history_size=25,
        tolerance_grad=1e-10,
        tolerance_change=1e-13,
        line_search_fn="strong_wolfe",
    )

    closure_calls = 0

    def objective():

        cr, ci = model.eigenvalue(ma, aa)

        dr = cr - cr_ref
        di = ci - ci_ref

        pr, pi = J.predict_modes(
            model, ma, aa, y, device
        )

        mode = (
            (pr-pr_ref).square()
            + (pi-pi_ref).square()
        ).sum(dim=1) / mode_norm

        spectral_sq = (
            dr.square() + di.square()
        ) / c_norm

        if args.variant == "LBFGS_STANDARD":

            rel = (
                (dr.square() + di.square())
                / (c_norm + 1e-6)
            ).mean()

            loss = (
                3.0 * dr.square().mean()
                + 6.0 * di.square().mean()
                + 0.20 * rel
                + 0.5 * mode.mean()
                + 100.0 * torch.relu(-ci)
                    .square().mean()
            )

            # Constant scaling of the objective.
            return 1000.0 * loss

        qc = (
            spectral_sq / (0.02**2)
        ).reshape(-1)

        qp = (
            mode / (0.05**2)
        ).reshape(-1)

        qpos = (
            torch.relu(margin-ci) / 1e-3
        ).square().reshape(-1)

        q = torch.cat([qc, qp, qpos])

        need(q.numel() == 126,
             "unexpected objective dimension")

        return (
            TAU * (
                torch.logsumexp(q / TAU, dim=0)
                - math.log(q.numel())
            )
            + 0.1 * q.mean()
        )

    def closure():

        nonlocal closure_calls

        optimizer.zero_grad(
            set_to_none=True
        )

        loss = objective()

        need(
            torch.isfinite(loss).item(),
            "nonfinite objective"
        )

        loss.backward()

        need(
            all(
                p.grad is not None
                and torch.isfinite(p.grad).all().item()
                for p in params
            ),
            "missing/nonfinite gradient"
        )

        closure_calls += 1

        return loss

    history = []

    n_outer = 1 if args.smoke else 30

    for outer in range(1, n_outer+1):

        model.train()

        optimizer.step(closure)

        with torch.no_grad():

            loss_after = float(
                objective().item()
            )

        need(
            np.isfinite(loss_after),
            "nonfinite post-update objective"
        )

        r, points = J.audit(
            model, A, C, P, y, gids, X,
            fixed_xy, fixed_y, device
        )

        state = optimizer.state[params[0]]

        r.update({
            "outer": outer,
            "lbfgs_iterations": int(
                state.get("n_iter", 0)
            ),
            "closure_calls": closure_calls,
            "objective": loss_after,
            "all_42_pass": (
                r["train_joint_positive"] == 42
            ),
        })

        r["physics_ratio_to_B34"] = {

            key: (
                r["fixed_physics"][key]
                / max(
                    b34_audit["fixed_physics"][key],
                    1e-30
                )
            )

            for key in ("pde", "robin")
        }

        points.to_csv(
            outdir
            / f"POINTWISE_OUTER{outer:03d}.csv",
            index=False,
            mode="x"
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
                "lbfgs_outer": outer,
                "lbfgs_iterations": r[
                    "lbfgs_iterations"
                ],
                "parent_checkpoint": str(
                    parent_cp.relative_to(ROOT)
                ),
                "parent_sha256": sha(parent_cp),
                "original_B34_sha256": J.PARENT_SHA,
                "paired_release_sha256": J.DATA_SHA,
                "spectral_anchors": 42,
                "modal_anchors": 42,
                "spectral_only_anchors": 0,
                "physics_gradient_enabled": False,
                "audit": r,
                "status": (
                    "CAPACITY_DIAGNOSTIC_NOT_FROZEN"
                ),
            }, f)

        r["checkpoint"] = cp.name
        r["checkpoint_sha256"] = sha(cp)

        history.append(r)

        with (
            outdir / "HISTORY.jsonl"
        ).open("a") as f:

            f.write(
                json.dumps(
                    r, allow_nan=False
                ) + "\n"
            )

        print(
            "B42_LBFGS_STEP",
            outer,
            "ITER", r["lbfgs_iterations"],
            "CLOSURES", closure_calls,
            "LOSS", loss_after,
            "SPEC", r["train_spectral"],
            "MODE", r["train_modal"],
            "POS", r["train_positive"],
            "JOINT_POS",
            r["train_joint_positive"],
            "SPEC_MAX", r["spectral_max"],
            "MODE_MAX", r["modal_max"],
            "PHYS_NEG", r["phys_negative"],
            "PDE_RATIO",
            r["physics_ratio_to_B34"]["pde"],
            "ROBIN_RATIO",
            r["physics_ratio_to_B34"]["robin"],
            flush=True,
        )

        if r["all_42_pass"]:

            print(
                "B42_LBFGS_ALL42_REACHED",
                outer,
                flush=True
            )

            break

    json_new(
        outdir / "RUN_MANIFEST.json",
        {
            "status": (
                "SMOKE_COMPLETE"
                if args.smoke
                else "LBFGS_DIAGNOSTIC_COMPLETE"
            ),
            "variant": args.variant,
            "trainer_sha256": sha(__file__),
            "parent_checkpoint": str(
                parent_cp.relative_to(ROOT)
            ),
            "parent_sha256": sha(parent_cp),
            "original_B34_sha256": J.PARENT_SHA,
            "paired_release_sha256": J.DATA_SHA,
            "supervision": BUDGET,
            "physics_gradient_enabled": False,
            "validation_labels_used": False,
            "reference_test_labels_used": False,
            "history": history,
            "final": history[-1],
        }
    )

    print(
        "B42_LBFGS_SMOKE_PASS"
        if args.smoke
        else "B42_LBFGS_COMPLETE",
        args.variant,
        flush=True
    )


if __name__ == "__main__":
    main()

