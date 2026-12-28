#!/usr/bin/env python3

"""Strict paired-anchor B42 training.

Exactly 42 paired classical references.
No additional classical labels or validation guards.
"""

from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from code.models.global_kh_pinn import (
    GlobalKHPINN,
    multiplied_pressure_residual,
    asymptotic_robin_residual,
)

DATA = ROOT / (
    "assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1"
)

RUN = ROOT / (
    "results/learning/global_pinn/"
    "C31_B42_STRICT_JOINT_V1"
)

INPUTS = RUN / "inputs"

DATA_SHA = (
    "41f89fa0014e00a88a2bfb8e3cf5779ea"
    "3de969a8b4e2d4feec5b5ca824fc8d6"
)

PARENT_SHA = (
    "b2e3dd84fc87d323463e05f2c2fb3fc645"
    "a2a0eba36d52f35f86a9bbc5ae3509"
)

SEED = 34567
DTYPE = torch.float64

WEIGHTS = {
    "W_B34": {
        "pde": 100.0,
        "robin": 3.0,
        "cr_anchor": 8.0,
        "ci_anchor": 6.0,
        "mode_anchor": 0.6,
        "ci_negative": 100.0,
        "relative": 0.0,
    },
    "W_A42": {
        "pde": 1.0,
        "robin": 0.3,
        "cr_anchor": 3.0,
        "ci_anchor": 6.0,
        "mode_anchor": 0.5,
        "ci_negative": 1.0,
        "relative": 0.20,
    },
}

CFG = {
    "M_min": 0.0,
    "M_max": 1.493,
    "alpha_min": 0.001,
    "alpha_max": 0.999,
}


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError("B42_STOP: " + msg)


def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()


def json_new(path, record):
    with Path(path).open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


def load_inputs():

    need(
        sha(DATA / "MANIFEST.json") == DATA_SHA,
        "dataset manifest changed",
    )

    m = json.loads(
        (DATA / "MANIFEST.json").read_text()
    )

    for k in (
        "n_unique_anchors",
        "n_spectral_anchors",
        "n_modal_anchors",
    ):
        need(m[k] == 42, "wrong paired budget")

    need(
        m["n_spectral_only_anchors"] == 0,
        "additional spectral supervision forbidden",
    )

    for name, digest in m["artifact_sha256"].items():
        need(
            sha(DATA / name) == digest,
            "dataset artifact changed",
        )

    with np.load(
        DATA / "TRAIN_B_42_MODES.npz",
        allow_pickle=False,
    ) as z:

        need(str(z["branch"]) == "B", "wrong branch")

        A = np.column_stack([z["Mach"], z["alpha"]])

        C = z["cr"] + 1j*z["ci"]

        P = z["p_real"] + 1j*z["p_imag"]

        y = z["y"].copy()
        gids = z["global_index"].copy()

    need(A.shape == (42, 2), "wrong anchor shape")
    need(C.shape == (42,), "wrong spectral shape")
    need(P.shape == (42, 751), "wrong modal shape")

    need(
        len(np.unique(A, axis=0)) == 42,
        "duplicate supervised coordinates",
    )

    need(len(np.unique(gids)) == 42, "duplicate IDs")

    need(
        np.isfinite(C).all() and np.all(C.imag > 0),
        "invalid classical spectrum",
    )

    need(np.isfinite(P).all(), "invalid classical modes")

    positive = y >= 0
    y = y[positive]
    P = P[:, positive]

    need(P.shape == (42, 376), "wrong positive grid")

    pm = json.loads(
        (INPUTS / "PHYS_MANIFEST.json").read_text()
    )

    path = INPUTS / "PHYS_COORDS.csv"

    need(
        pm["paired_release_manifest_sha256"] == DATA_SHA,
        "physics pool provenance mismatch",
    )

    need(pm["n_classical_labels"] == 0,
         "physics labels forbidden")

    need(
        sha(path) == pm["coordinate_sha256"],
        "physics coordinates changed",
    )

    pool = pd.read_csv(path)

    need(
        list(pool.columns) == ["Mach", "alpha"],
        "physics pool contains forbidden columns",
    )

    X = pool.to_numpy(np.float64)

    need(len(X) == pm["n_coordinates"],
         "physics pool size mismatch")

    need(np.isfinite(X).all(), "invalid collocation pool")

    parent = ROOT / m["parent_checkpoint"]

    need(sha(parent) == PARENT_SHA, "B34 changed")

    print(
        "B42_INPUTS_PASS",
        "SPECTRAL", len(C),
        "MODAL", len(P),
        "EXTRA_SPECTRAL", 0,
        "PHYS", len(X),
        flush=True,
    )

    return A, C, P, y, gids, X, parent


def T(x, device):
    return torch.as_tensor(
        x, dtype=DTYPE, device=device
    )


def lr_at(step):

    if step <= 750:
        return 3e-5

    if step <= 1500:
        return 1e-5

    return 3e-6


def make_model(parent, device):

    ck = torch.load(
        parent,
        map_location="cpu",
        weights_only=False,
    )

    need(ck["branch"] == "B", "wrong parent branch")
    need(ck["budget"] == 34, "wrong parent budget")
    need(ck["config"] == CFG, "parent config changed")

    model = GlobalKHPINN(
        branch="B", **CFG
    ).to(device=device, dtype=DTYPE)

    model.load_state_dict(ck["model"], strict=True)

    for p in model.parameters():
        p.requires_grad_(True)

    n = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    need(n == 189924, "trainable parameter mismatch")

    return model


def sample_physics(X, rng):

    ids = rng.integers(0, len(X), size=512)

    yy = np.concatenate([
        rng.uniform(0, 4, size=384),
        rng.uniform(4, 15, size=128),
    ])

    rng.shuffle(yy)

    return X[ids], yy


def physics_terms(model, xy, yy, device):

    M = T(xy[:, 0:1], device)
    a = T(xy[:, 1:2], device)

    y = T(
        yy[:, None], device
    ).requires_grad_(True)

    out = model(M, a, y)

    rr, ri = multiplied_pressure_residual(
        M=M,
        alpha=a,
        y=y,
        cr=out["cr"],
        ci=out["ci"],
        pr=out["pr"],
        pi=out["pi"],
    )

    pde = (rr.square() + ri.square()).mean()

    yL = torch.full(
        (len(xy), 1),
        15.0,
        dtype=DTYPE,
        device=device,
        requires_grad=True,
    )

    outL = model(M, a, yL)

    br, bi = asymptotic_robin_residual(
        M=M,
        alpha=a,
        y=yL,
        cr=outL["cr"],
        ci=outL["ci"],
        pr=outL["pr"],
        pi=outL["pi"],
    )

    robin = (br.square() + bi.square()).mean()

    _, ci = model.eigenvalue(M, a)

    neg = torch.relu(-ci).square().mean()

    return {
        "pde": pde,
        "robin": robin,
        "ci_negative": neg,
    }


def predict_modes(model, ma, aa, y, device):

    n = len(ma)
    ny = len(y)

    out = model(
        ma.repeat_interleave(ny, dim=0),
        aa.repeat_interleave(ny, dim=0),
        T(np.tile(y, n)[:, None], device),
    )

    return (
        out["pr"].reshape(n, ny),
        out["pi"].reshape(n, ny),
    )


def supervised_terms(
    model, ma, aa, cr_ref, ci_ref,
    P, y, indices, device,
):

    cr, ci = model.eigenvalue(ma, aa)

    dr = cr - cr_ref
    di = ci - ci_ref

    pr, pi = predict_modes(
        model, ma, aa, y[indices], device
    )

    tr = T(P[:, indices].real, device)
    ti = T(P[:, indices].imag, device)

    mode = (
        ((pr-tr).square() + (pi-ti).square())
        .sum(dim=1)
        / (
            tr.square() + ti.square()
        ).sum(dim=1).clamp_min(1e-30)
    ).mean()

    relative = (
        (dr.square() + di.square())
        / (
            cr_ref.square()
            + ci_ref.square()
            + 1e-6
        )
    ).mean()

    return {
        "cr_anchor": dr.square().mean(),
        "ci_anchor": di.square().mean(),
        "mode_anchor": mode,
        "relative": relative,
    }


def audit(
    model, A, C, P, y, gids, X,
    fixed_xy, fixed_y, device,
):

    was_training = model.training
    model.eval()

    ma = T(A[:, 0:1], device)
    aa = T(A[:, 1:2], device)

    with torch.no_grad():

        cr, ci = model.eigenvalue(ma, aa)

        pred = (
            cr.cpu().numpy().reshape(-1)
            + 1j*ci.cpu().numpy().reshape(-1)
        )

        pr, pi = predict_modes(
            model, ma, aa, y, device
        )

        pp = (
            pr.cpu().numpy()
            + 1j*pi.cpu().numpy()
        )

        phys_ci = []

        for lo in range(0, len(X), 512):

            q = X[lo:lo+512]

            _, ip = model.eigenvalue(
                T(q[:, 0:1], device),
                T(q[:, 1:2], device),
            )

            phys_ci.extend(
                ip.cpu().numpy().reshape(-1)
            )

    need(np.isfinite(pred).all(), "nonfinite spectrum")
    need(np.isfinite(pp).all(), "nonfinite mode")

    spectral = np.abs(pred-C) / np.abs(C)

    ci_abs = np.abs(pred.imag-C.imag)

    ci_rel = ci_abs / np.abs(C.imag)

    mode_direct = (
        np.linalg.norm(pp-P, axis=1)
        / np.linalg.norm(P, axis=1)
    )

    phase = np.angle(
        np.sum(np.conj(P)*pp, axis=1)
    )

    aligned = pp*np.exp(-1j*phase[:, None])

    modal = (
        np.linalg.norm(aligned-P, axis=1)
        / np.linalg.norm(P, axis=1)
    )

    spec_ok = spectral < .02
    mode_ok = modal < .05
    pos_ok = pred.imag > 0
    joint = spec_ok & mode_ok
    joint_pos = joint & pos_ok

    with torch.enable_grad():

        terms = physics_terms(
            model, fixed_xy, fixed_y, device
        )

        fixed = {
            k: float(v.detach().item())
            for k, v in terms.items()
        }

    need(
        np.isfinite(list(fixed.values())).all(),
        "invalid physics audit"
    )

    phys_ci = np.asarray(phys_ci)

    need(np.isfinite(phys_ci).all(), "invalid physics ci")

    result = {
        "train_spectral": int(spec_ok.sum()),
        "train_modal": int(mode_ok.sum()),
        "train_positive": int(pos_ok.sum()),
        "train_joint": int(joint.sum()),
        "train_joint_positive": int(joint_pos.sum()),
        "old34_joint_positive": int(joint_pos[:34].sum()),
        "new8_joint_positive": int(joint_pos[34:].sum()),
        "spectral_mean": float(spectral.mean()),
        "spectral_max": float(spectral.max()),
        "modal_mean": float(modal.mean()),
        "modal_max": float(modal.max()),
        "modal_direct_max": float(mode_direct.max()),
        "ci_absolute_mean": float(ci_abs.mean()),
        "ci_absolute_max": float(ci_abs.max()),
        "ci_relative_median": float(np.median(ci_rel)),
        "ci_relative_max": float(ci_rel.max()),
        "phys_negative": int((phys_ci < 0).sum()),
        "phys_min_ci": float(phys_ci.min()),
        "fixed_physics": fixed,
        "failed_gids": gids[~joint_pos].tolist(),
    }

    points = pd.DataFrame({
        "global_index": gids,
        "Mach": A[:, 0],
        "alpha": A[:, 1],
        "cr_ref": C.real,
        "ci_ref": C.imag,
        "cr_pred": pred.real,
        "ci_pred": pred.imag,
        "spectral_error": spectral,
        "ci_absolute_error": ci_abs,
        "ci_relative_error": ci_rel,
        "modal_direct_error": mode_direct,
        "modal_aligned_error": modal,
        "spectral_pass": spec_ok,
        "modal_pass": mode_ok,
        "positive_pass": pos_ok,
        "joint_positive_pass": joint_pos,
    })

    model.train(was_training)

    return result, points


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--variant",
        choices=list(WEIGHTS),
        required=True,
    )

    ap.add_argument(
        "--steps",
        type=int,
        choices=[2, 2000],
        required=True,
    )

    args = ap.parse_args()

    torch.set_num_threads(1)

    smoke = args.steps == 2

    device = torch.device(
        "cpu" if smoke else "cuda"
    )

    if not smoke:
        need(torch.cuda.is_available(), "CUDA unavailable")

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    rng = np.random.default_rng(SEED)

    A, C, P, y, gids, X, parent = load_inputs()

    model = make_model(parent, device)

    weights = WEIGHTS[args.variant]

    outdir = RUN / (
        f"{args.variant}_steps{args.steps}"
    )

    outdir.mkdir(parents=False, exist_ok=False)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=3e-5
    )

    ma = T(A[:, 0:1], device)
    aa = T(A[:, 1:2], device)

    cr_ref = T(C.real[:, None], device)
    ci_ref = T(C.imag[:, None], device)

    # Independent RNG for a fixed physics diagnostic.
    fixed_rng = np.random.default_rng(20261125)

    fixed_xy, fixed_y = sample_physics(
        X, fixed_rng
    )

    with (outdir / "FIXED_PHYSICS.npz").open("xb") as f:

        np.savez(
            f, xy=fixed_xy, y=fixed_y
        )

    baseline, points = audit(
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

    for k, v in expected.items():

        need(
            baseline[k] == v,
            f"B34 baseline replay mismatch {k}",
        )

    print("B42_BASELINE_REPLAY_PASS", flush=True)

    points.to_csv(
        outdir / "POINTWISE_STEP0000.csv",
        index=False,
        mode="x",
    )

    json_new(
        outdir / "BASELINE.json",
        baseline
    )

    history = []

    def save_audit(step, losses):

        result, points = audit(
            model, A, C, P, y, gids, X,
            fixed_xy, fixed_y, device
        )

        result["step"] = step
        result["learning_rate"] = lr_at(step)
        result["last_batch_losses"] = losses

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

        result["all_42_pass"] = (
            result["train_joint_positive"] == 42
        )

        points.to_csv(
            outdir / f"POINTWISE_STEP{step:04d}.csv",
            index=False,
            mode="x",
        )

        checkpoint = outdir / (
            "checkpoint.pt"
            if step == args.steps
            else f"checkpoint_step{step:04d}.pt"
        )

        record = {
            "model": model.state_dict(),
            "model_class": "GlobalKHPINN",
            "branch": "B",
            "budget": 42,
            "seed": SEED,
            "steps": step,
            "config": CFG,
            "weights": weights,
            "variant": args.variant,
            "parent_checkpoint": str(
                parent.relative_to(ROOT)
            ),
            "parent_sha256": PARENT_SHA,
            "paired_release_sha256": DATA_SHA,
            "spectral_anchors": 42,
            "modal_anchors": 42,
            "spectral_only_anchors": 0,
            "audit": result,
            "status": "TRAINED_CANDIDATE_NOT_FROZEN",
        }

        with checkpoint.open("xb") as f:
            torch.save(record, f)

        result["checkpoint"] = checkpoint.name

        result["checkpoint_sha256"] = sha(checkpoint)

        history.append(result)

        with (outdir / "HISTORY.jsonl").open("a") as f:

            f.write(json.dumps(
                result, allow_nan=False
            ) + "\n")

        print(
            "B42_STEP",
            step,
            "SPEC", result["train_spectral"],
            "MODE", result["train_modal"],
            "POS", result["train_positive"],
            "JOINT_POS", result["train_joint_positive"],
            "OLD34", result["old34_joint_positive"],
            "NEW8", result["new8_joint_positive"],
            "SPEC_MAX", result["spectral_max"],
            "MODE_MAX", result["modal_max"],
            "CI_REL_MEDIAN", result["ci_relative_median"],
            "PDE_RATIO", result["physics_ratio"]["pde"],
            "ROBIN_RATIO", result["physics_ratio"]["robin"],
            "PHYS_NEG", result["phys_negative"],
            flush=True,
        )

    print(
        "B42_TRAIN_START",
        args.variant,
        "STEPS", args.steps,
        "WEIGHTS", weights,
        flush=True,
    )

    model.train()

    for step in range(1, args.steps+1):

        lr = lr_at(step)

        for group in optimizer.param_groups:
            group["lr"] = lr

        sampled_xy, sampled_y = sample_physics(
            X, rng
        )

        # Same 42 anchors at every iteration.
        # Only the spatial points within each mode vary.

        indices = rng.choice(
            len(y), size=64, replace=False
        )

        losses = physics_terms(
            model, sampled_xy,
            sampled_y, device
        )

        losses.update(
            supervised_terms(
                model,
                ma, aa, cr_ref, ci_ref,
                P, y, indices, device,
            )
        )

        total = sum(
            weights[k]*v
            for k, v in losses.items()
        )

        need(
            torch.isfinite(total).item(),
            f"nonfinite loss at step {step}",
        )

        optimizer.zero_grad(set_to_none=True)

        total.backward()

        need(
            all(
                p.grad is not None
                and torch.isfinite(p.grad).all().item()
                for p in model.parameters()
            ),
            f"missing or nonfinite gradient at {step}",
        )

        optimizer.step()

        if (
            step == 1
            or step % 100 == 0
            or step == args.steps
        ):

            batch = {
                k: float(v.detach().item())
                for k, v in losses.items()
            }

            batch["total"] = float(total.detach().item())

            save_audit(step, batch)

    json_new(
        outdir / "RUN_MANIFEST.json",
        {
            "status": (
                "SMOKE_COMPLETE"
                if smoke
                else "TRAIN_COMPLETED_NOT_FROZEN"
            ),
            "variant": args.variant,
            "steps": args.steps,
            "seed": SEED,
            "paired_release_sha256": DATA_SHA,
            "parent_sha256": PARENT_SHA,
            "trainer_sha256": sha(__file__),
            "physics_coordinate_sha256": sha(
                INPUTS / "PHYS_COORDS.csv"
            ),
            "weights": weights,
            "supervision": {
                "spectral": 42,
                "modal": 42,
                "unique_coordinates": 42,
                "spectral_only": 0,
            },
            "baseline": baseline,
            "history": history,
            "final": history[-1],
            "validation_labels_used": False,
            "reference_test_labels_used": False,
        }
    )

    print(
        "B42_SMOKE_PASS"
        if smoke
        else "B42_TRAIN_COMPLETE",
        args.variant,
        flush=True,
    )


if __name__ == "__main__":
    main()

