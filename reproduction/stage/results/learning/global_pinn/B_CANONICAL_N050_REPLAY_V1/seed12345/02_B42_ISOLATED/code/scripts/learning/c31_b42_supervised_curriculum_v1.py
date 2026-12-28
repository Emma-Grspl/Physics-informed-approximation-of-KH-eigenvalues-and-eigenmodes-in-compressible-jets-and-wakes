#!/usr/bin/env python3

"""B42 supervised capacity and loss-conditioning diagnostic.

Exactly 42 paired anchors.
No PDE or Robin gradients during phase 1.
Physics residuals are measured for diagnostics only.
No external classical labels.
"""

from pathlib import Path
import argparse
import importlib.util
import hashlib
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(ROOT))

PREVIOUS = ROOT / (
    "code/scripts/learning/"
    "c31_b42_strict_joint_v1.py"
)

spec = importlib.util.spec_from_file_location(
    "b42_strict_joint", str(PREVIOUS)
)

J = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = J
spec.loader.exec_module(J)

OUT = ROOT / (
    "results/learning/global_pinn/"
    "C31_B42_SUPERVISED_CURRICULUM_V1"
)

VARIANTS = {
    "SUP_STANDARD": 0.0,
    "SUP_BALANCED_CI": 0.01,
}

WEIGHTS = {
    "cr_anchor": 3.0,
    "ci_anchor": 6.0,
    "mode_anchor": 0.5,
    "relative": 0.20,
    "anchor_negative": 100.0,
}

CI_FLOOR = 1e-3

STEPS = 4000

SEED = 34567


def need(ok, msg):

    if not bool(ok):
        raise RuntimeError("B42_SUP_STOP: " + msg)


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def json_new(path, record):

    with Path(path).open("x") as f:

        json.dump(
            record, f,
            indent=2, allow_nan=False
        )

        f.write("\n")


def lr_at(step):

    if step <= 1500:
        return 1e-4

    if step <= 3000:
        return 3e-5

    return 1e-5


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--variant",
        choices=list(VARIANTS),
        required=True,
    )

    ap.add_argument(
        "--steps",
        type=int,
        choices=(2, STEPS),
        required=True,
    )

    args = ap.parse_args()

    smoke = args.steps == 2

    torch.set_num_threads(1)

    if not smoke:
        need(
            torch.cuda.is_available(),
            "CUDA unavailable"
        )

    device = torch.device(
        "cpu" if smoke else "cuda"
    )

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    A, C, P, y, gids, X, parent = J.load_inputs()

    need(len(A) == len(C) == len(P) == 42,
         "wrong supervision budget")

    need(P.shape == (42, 376),
         "wrong modal tensor")

    need(len(X) == 4201,
         "physics pool changed")

    model = J.make_model(parent, device)

    need(
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ) == 189924,
        "wrong trainable parameter count"
    )

    outdir = OUT / (
        f"{args.variant}_steps{args.steps}"
    )

    outdir.mkdir(
        parents=True,
        exist_ok=False
    )

    # Reuse exactly the previous fixed physics audit.
    # These coordinates have no classical labels.

    fixed_a = J.RUN / (
        "W_A42_steps2000/FIXED_PHYSICS.npz"
    )

    fixed_b = J.RUN / (
        "W_B34_steps2000/FIXED_PHYSICS.npz"
    )

    with np.load(fixed_a, allow_pickle=False) as z:

        fixed_xy = z["xy"].copy()
        fixed_y = z["y"].copy()

    with np.load(fixed_b, allow_pickle=False) as z:

        need(
            np.array_equal(fixed_xy, z["xy"]),
            "previous physics audits differ"
        )

        need(
            np.array_equal(fixed_y, z["y"]),
            "previous spatial audits differ"
        )

    need(fixed_xy.shape == (512, 2),
         "invalid fixed physics shape")

    need(fixed_y.shape == (512,),
         "invalid fixed y shape")

    ma = J.T(A[:, 0:1], device)
    aa = J.T(A[:, 1:2], device)

    cr_ref = J.T(C.real[:, None], device)
    ci_ref = J.T(C.imag[:, None], device)

    ci_scale = ci_ref.clamp_min(CI_FLOOR)

    indices = np.arange(len(y))

    need(len(indices) == 376,
         "full modal grid required")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr_at(1)
    )

    baseline, points = J.audit(
        model, A, C, P, y, gids, X,
        fixed_xy, fixed_y, device
    )

    expected = {
        "train_spectral": 26,
        "train_modal": 41,
        "train_positive": 40,
        "train_joint": 25,
        "train_joint_positive": 23,
    }

    for key, value in expected.items():

        need(
            baseline[key] == value,
            "B34 baseline mismatch: " + key
        )

    json_new(
        outdir / "BASELINE.json",
        baseline
    )

    points.to_csv(
        outdir / "POINTWISE_STEP0000.csv",
        index=False,
        mode="x",
    )

    history = []

    def save_audit(step, losses):

        # Physics is evaluated but never backpropagated
        # into the optimizer.

        result, points = J.audit(
            model, A, C, P, y, gids, X,
            fixed_xy, fixed_y, device
        )

        result.update({
            "step": step,
            "learning_rate": lr_at(step),
            "last_batch_losses": losses,
            "all_42_pass": (
                result["train_joint_positive"] == 42
            ),
        })

        result["physics_ratio"] = {

            key: (
                result["fixed_physics"][key]
                / max(
                    baseline["fixed_physics"][key],
                    1e-30
                )
            )

            for key in ("pde", "robin")
        }

        points.to_csv(
            outdir / f"POINTWISE_STEP{step:04d}.csv",
            index=False,
            mode="x",
        )

        cp = outdir / (
            "checkpoint.pt"
            if step == args.steps
            else f"checkpoint_step{step:04d}.pt"
        )

        with cp.open("xb") as f:

            torch.save({
                "model": model.state_dict(),
                "model_class": "GlobalKHPINN",
                "branch": "B",
                "budget": 42,
                "config": J.CFG,
                "seed": SEED,
                "steps": step,
                "variant": args.variant,
                "parent_checkpoint": str(
                    parent.relative_to(ROOT)
                ),
                "parent_sha256": J.PARENT_SHA,
                "paired_release_sha256": J.DATA_SHA,
                "spectral_anchors": 42,
                "modal_anchors": 42,
                "spectral_only_anchors": 0,
                "weights": WEIGHTS,
                "scaled_ci_weight": VARIANTS[args.variant],
                "scaled_ci_floor": CI_FLOOR,
                "pde_gradient_enabled": False,
                "robin_gradient_enabled": False,
                "audit": result,
                "status": (
                    "SUPERVISED_DIAGNOSTIC_NOT_FROZEN"
                ),
            }, f)

        result["checkpoint"] = cp.name
        result["checkpoint_sha256"] = sha(cp)

        history.append(result)

        with (
            outdir / "HISTORY.jsonl"
        ).open("a") as f:

            f.write(
                json.dumps(
                    result,
                    allow_nan=False
                ) + "\n"
            )

        print(
            "B42_SUP_STEP", step,
            "SPEC", result["train_spectral"],
            "MODE", result["train_modal"],
            "POS", result["train_positive"],
            "JOINT_POS", result["train_joint_positive"],
            "OLD34", result["old34_joint_positive"],
            "NEW8", result["new8_joint_positive"],
            "SPEC_MAX", result["spectral_max"],
            "MODE_MAX", result["modal_max"],
            "CI_ABS_MAX", result["ci_absolute_max"],
            "CI_REL_MEDIAN", result["ci_relative_median"],
            "CI_REL_MAX", result["ci_relative_max"],
            "PDE_RATIO", result["physics_ratio"]["pde"],
            "ROBIN_RATIO", result["physics_ratio"]["robin"],
            "PHYS_NEG", result["phys_negative"],
            flush=True,
        )

    print(
        "B42_SUP_START",
        args.variant,
        "STEPS", args.steps,
        "PAIRED_ANCHORS", 42,
        "SPECTRAL_ONLY", 0,
        "MODAL_POINTS_PER_ANCHOR", len(indices),
        "CI_WEIGHT", VARIANTS[args.variant],
        flush=True,
    )

    model.train()

    for step in range(1, args.steps + 1):

        for group in optimizer.param_groups:

            group["lr"] = lr_at(step)

        # All 42 pairs and the full positive modal grid.
        # No physics loss enters this computation graph.

        losses = J.supervised_terms(
            model, ma, aa, cr_ref, ci_ref,
            P, y, indices, device
        )

        _, ci = model.eigenvalue(ma, aa)

        losses["anchor_negative"] = (
            torch.relu(-ci).square().mean()
        )

        scaled_error = (
            (ci - ci_ref) / ci_scale
        )

        scaled_ci = F.smooth_l1_loss(
            scaled_error,
            torch.zeros_like(scaled_error),
            beta=1.0,
        )

        total = sum(
            WEIGHTS[key] * losses[key]
            for key in WEIGHTS
        )

        total = (
            total
            + VARIANTS[args.variant] * scaled_ci
        )

        need(
            torch.isfinite(total).item(),
            "nonfinite supervised loss"
        )

        optimizer.zero_grad(set_to_none=True)

        total.backward()

        need(
            all(
                p.grad is not None
                and torch.isfinite(p.grad).all().item()
                for p in model.parameters()
            ),
            "missing or nonfinite gradient"
        )

        optimizer.step()

        if (
            step == 1
            or step % 100 == 0
            or step == args.steps
        ):

            batch = {
                key: float(value.detach().item())
                for key, value in losses.items()
            }

            batch["scaled_ci"] = float(
                scaled_ci.detach().item()
            )

            batch["total"] = float(
                total.detach().item()
            )

            save_audit(step, batch)

    json_new(
        outdir / "RUN_MANIFEST.json",
        {
            "status": (
                "SMOKE_COMPLETE"
                if smoke
                else "SUPERVISED_DIAGNOSTIC_COMPLETE"
            ),
            "variant": args.variant,
            "steps": args.steps,
            "seed": SEED,
            "trainer_sha256": sha(__file__),
            "previous_trainer_sha256": sha(PREVIOUS),
            "parent_sha256": J.PARENT_SHA,
            "paired_release_sha256": J.DATA_SHA,
            "fixed_physics_source_sha256": sha(fixed_a),
            "supervision": {
                "spectral": 42,
                "modal": 42,
                "unique_coordinates": 42,
                "spectral_only": 0,
            },
            "weights": WEIGHTS,
            "scaled_ci_weight": VARIANTS[args.variant],
            "ci_floor": CI_FLOOR,
            "modal_points_per_anchor": len(indices),
            "physics_gradient_enabled": False,
            "validation_labels_used": False,
            "reference_test_labels_used": False,
            "baseline": baseline,
            "history": history,
            "final": history[-1],
        }
    )

    print(
        "B42_SUP_SMOKE_PASS"
        if smoke
        else "B42_SUP_COMPLETE",
        args.variant,
        flush=True,
    )


if __name__ == "__main__":
    main()

