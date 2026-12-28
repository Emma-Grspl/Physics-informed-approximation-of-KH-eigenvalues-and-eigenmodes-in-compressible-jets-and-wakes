#!/usr/bin/env python3

"""B42-C2 local supervised specialization.

Frozen geometry, 42 unique paired classical references.
No additional spectral labels.
No physics gradients during local specialization.
"""

from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

BASE = ROOT / "results/learning/global_pinn"
RUN = BASE / "C31_B42_ATLAS_C2_V1"
INPUTS = RUN / "inputs"

PREVIOUS = ROOT / (
    "code/scripts/learning/c31_b42_strict_joint_v1.py"
)

spec = importlib.util.spec_from_file_location(
    "b42_strict", str(PREVIOUS)
)

J = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = J
spec.loader.exec_module(J)

GEOMETRY_SHA = (
    "6c437ea3844de41b31da724926775c562"
    "fcadd783bb3c4306c94b07343318c74"
)

PARENT_SHA = (
    "023e4dc7d2bf2c49bef32d2caf73bd23"
    "df4e433e0e71f5662f7dd9cd9e4a648b"
)

SEED = 34567

SPEC_TARGET = 0.018
MODE_TARGET = 0.045
POS_SCALE = 1e-4
TAU = 0.10


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError("C2_STOP: " + msg)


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


def load_atlas():

    mp = INPUTS / "ATLAS_MANIFEST.json"

    need(
        sha(mp) == GEOMETRY_SHA,
        "geometry manifest changed"
    )

    m = json.loads(mp.read_text())

    need(
        m["status"] == "GEOMETRY_FROZEN_NOT_TRAINED",
        "unexpected geometry status"
    )

    need(m["n_experts"] == 2, "wrong atlas size")

    need(
        m["unique_spectral_anchors"]
        == m["unique_modal_anchors"] == 42,
        "incorrect unique paired budget"
    )

    need(m["spectral_only_anchors"] == 0,
         "forbidden spectral-only anchors")

    need(m["paired_release_sha256"] == J.DATA_SHA,
         "paired dataset changed")

    need(m["original_B34_sha256"] == J.PARENT_SHA,
         "original ancestry changed")

    need(m["test_labels_used"] is False,
         "forbidden test labels")

    need(
        m["strict_loader_sha256"] == sha(PREVIOUS),
        "loader source changed"
    )

    need(
        m["physics_coordinate_sha256"]
        == sha(J.INPUTS / "PHYS_COORDS.csv"),
        "physics coordinate source changed"
    )

    for name, digest in m["artifacts"].items():

        need(
            sha(INPUTS / name) == digest,
            "atlas artifact changed: " + name
        )

    A, C, P, y, gids, X, original = J.load_inputs()

    need(A.shape == (42, 2), "invalid anchor shape")
    need(P.shape == (42, 376), "invalid modal shape")
    need(X.shape == (4201, 2), "invalid physics shape")

    with np.load(
        INPUTS / "ATLAS_PARTITION.npz",
        allow_pickle=False
    ) as z:

        part = {
            k: z[k].copy() for k in z.files
        }

    need(
        np.array_equal(part["anchor_xy"], A),
        "TRAIN coordinates changed"
    )

    need(
        np.array_equal(part["global_index"], gids),
        "anchor ordering changed"
    )

    need(
        np.array_equal(part["physics_xy"], X),
        "physics coordinates changed"
    )

    cut = m["selected_partition"]["cut"]
    lo = m["selected_partition"]["overlap_min"]
    hi = m["selected_partition"]["overlap_max"]

    need(cut == 0.1, "unexpected routing threshold")

    a0 = part["anchor_mask_0"]
    a1 = part["anchor_mask_1"]

    x0 = part["physics_mask_0"]
    x1 = part["physics_mask_1"]

    need(a0.dtype == a1.dtype == np.bool_,
         "invalid anchor masks")

    need(x0.dtype == x1.dtype == np.bool_,
         "invalid physics masks")

    need(
        np.array_equal(a0, A[:, 1] <= hi)
        and np.array_equal(a1, A[:, 1] >= lo),
        "anchor masks inconsistent with geometry"
    )

    need(
        np.array_equal(x0, X[:, 1] <= hi)
        and np.array_equal(x1, X[:, 1] >= lo),
        "physics masks inconsistent with geometry"
    )

    need(
        np.array_equal(
            part["anchor_owner"],
            (A[:, 1] > cut).astype(np.int64)
        ),
        "invalid TRAIN routing"
    )

    need(
        np.array_equal(
            part["physics_owner"],
            (X[:, 1] > cut).astype(np.int64)
        ),
        "invalid physics routing"
    )

    need(int(a0.sum()) == 21, "wrong expert0 budget")
    need(int(a1.sum()) == 27, "wrong expert1 budget")
    need(int((a0 & a1).sum()) == 6, "wrong overlap")
    need(int((a0 | a1).sum()) == 42, "wrong union")

    need(int(x0.sum()) == 3390, "wrong expert0 physics")
    need(int(x1.sum()) == 2800, "wrong expert1 physics")

    need(
        int((x0 & x1).sum()) == 1989,
        "wrong physics overlap"
    )

    need(
        int((x0 | x1).sum()) == 4201,
        "wrong physics union"
    )

    need(
        sorted(gids[a0 & a1].tolist())
        == sorted([8981, 9124, 9157, 4530, 4537, 8503]),
        "shared anchors changed"
    )

    parent = ROOT / m["parent_checkpoint"]

    need(
        sha(parent) == PARENT_SHA
        == m["parent_checkpoint_sha256"],
        "global parent changed"
    )

    need(
        sha(parent.parent / "RUN_MANIFEST.json")
        == m["parent_manifest_sha256"],
        "parent manifest changed"
    )

    pm = json.loads(
        (parent.parent / "RUN_MANIFEST.json").read_text()
    )

    need(
        pm["status"] == "FEASIBILITY_COMPLETE",
        "parent campaign incomplete"
    )

    need(
        pm["validation_labels_used"] is False
        and pm["reference_test_labels_used"] is False,
        "forbidden parent supervision"
    )

    print(
        "C2_INPUTS_PASS",
        "UNIQUE_SPECTRAL", 42,
        "UNIQUE_MODAL", 42,
        "SPECTRAL_ONLY", 0,
        "LOCAL", [21, 27],
        "SHARED", 6,
        flush=True
    )

    return A, C, P, y, gids, X, original, parent, part


def load_model(original, parent, device):

    model = J.make_model(original, device)

    ck = torch.load(
        parent,
        map_location="cpu",
        weights_only=False
    )

    need(ck["branch"] == "B", "wrong parent branch")
    need(ck["budget"] == 42, "wrong parent budget")
    need(ck["config"] == J.CFG, "wrong config")

    need(
        ck["paired_release_sha256"] == J.DATA_SHA,
        "wrong dataset ancestry"
    )

    need(
        ck["original_B34_sha256"] == J.PARENT_SHA,
        "wrong B34 ancestry"
    )

    need(
        ck["spectral_anchors"]
        == ck["modal_anchors"] == 42
        and ck["spectral_only_anchors"] == 0,
        "wrong parent supervision"
    )

    model.load_state_dict(
        ck["model"], strict=True
    )

    need(
        sum(p.numel() for p in model.parameters())
        == 189924,
        "wrong model size"
    )

    need(
        all(p.requires_grad for p in model.parameters()),
        "unexpected frozen parameters"
    )

    return model


def rank(r):

    # Only paired TRAIN metrics enter model selection.
    return (
        -int(r["margin_pass"]),
        -r["train_joint_positive"],
        -r["train_spectral"],
        r["spectral_max"],
        r["modal_direct_max"],
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--expert", type=int,
        choices=(0, 1), required=True
    )

    ap.add_argument(
        "--smoke", action="store_true"
    )

    args = ap.parse_args()
    e = args.expert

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

    A, C, P, y, gids, X, original, parent, part = (
        load_atlas()
    )

    mask = part[f"anchor_mask_{e}"]
    xmask = part[f"physics_mask_{e}"]

    A = A[mask]
    C = C[mask]
    P = P[mask]
    gids = gids[mask]
    X = X[xmask]

    owner = part["anchor_owner"][mask]

    n = len(A)

    need(n == (21, 27)[e],
         "wrong local paired budget")

    need(
        P.shape == (n, 376),
        "wrong local mode tensor"
    )

    outdir = RUN / (
        f"EXPERT_{e}"
        + ("_smoke" if args.smoke else "")
    )

    outdir.mkdir(
        parents=False, exist_ok=False
    )

    model = load_model(
        original, parent, device
    )

    fixed_rng = np.random.default_rng(
        20261125 + e
    )

    fixed_xy, fixed_y = J.sample_physics(
        X, fixed_rng
    )

    with (
        outdir / "FIXED_PHYSICS.npz"
    ).open("xb") as f:

        np.savez(
            f, xy=fixed_xy, y=fixed_y
        )

    ma = J.T(A[:, 0:1], device)
    aa = J.T(A[:, 1:2], device)

    cr_ref = J.T(C.real[:, None], device)
    ci_ref = J.T(C.imag[:, None], device)

    pr_ref = J.T(P.real, device)
    pi_ref = J.T(P.imag, device)

    c_norm = (
        cr_ref.square() + ci_ref.square()
    ).clamp_min(1e-30)

    p_norm = (
        pr_ref.square() + pi_ref.square()
    ).sum(dim=1).clamp_min(1e-30)

    margin = torch.clamp(
        0.5*ci_ref, max=1e-3
    )

    params = list(model.parameters())

    optimizer = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=2 if args.smoke else 40,
        max_eval=6 if args.smoke else 60,
        history_size=50,
        tolerance_grad=1e-11,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe"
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
            torch.relu(margin-ci)
            / POS_SCALE
        ).square().reshape(-1)

        violations = torch.cat([
            torch.relu(qc-1.).square(),
            torch.relu(qp-1.).square(),
            qpos,
        ])

        need(
            violations.numel() == 3*n,
            "wrong local objective dimension"
        )

        smooth_max = TAU * (
            torch.logsumexp(
                violations / TAU, dim=0
            )
            - math.log(3*n)
        )

        return (
            smooth_max
            + 0.10*violations.mean()
            + 0.02*(qc.mean()+qp.mean())
        )

    def closure():

        nonlocal calls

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
            "missing or nonfinite gradient"
        )

        calls += 1

        return loss

    history = []
    baseline_physics = None

    def save_audit(outer):

        nonlocal baseline_physics

        r, points = J.audit(
            model, A, C, P, y, gids, X,
            fixed_xy, fixed_y, device
        )

        # These two historical group counters do not
        # apply to a local subset of B42.
        r.pop("old34_joint_positive", None)
        r.pop("new8_joint_positive", None)

        with torch.no_grad():

            loss = float(objective().item())
            _, ci = model.eigenvalue(ma, aa)

            deficit = float(
                torch.relu(margin-ci).max().item()
            )

        need(np.isfinite(loss), "nonfinite audit loss")

        points["owner"] = owner
        points["expert"] = e

        owned = points["owner"] == e

        r.update({
            "expert": e,
            "outer": outer,
            "iterations": int(
                optimizer.state[params[0]].get(
                    "n_iter", 0
                )
            ),
            "closure_calls": calls,
            "objective": loss,
            "n_local": n,
            "n_owned": int(owned.sum()),
            "owned_joint_positive": int(
                points.loc[
                    owned, "joint_positive_pass"
                ].sum()
            ),
            "margin_deficit": deficit,
            "all_local_pass": (
                r["train_joint_positive"] == n
            ),
            "margin_pass": (
                r["train_joint_positive"] == n
                and r["spectral_max"] < SPEC_TARGET
                and r["modal_direct_max"] < MODE_TARGET
                and deficit <= 1e-8
            ),
        })

        if outer == 0:

            baseline_physics = dict(
                r["fixed_physics"]
            )

        r["physics_ratio_to_parent"] = {
            key: (
                r["fixed_physics"][key]
                / max(baseline_physics[key], 1e-30)
            )
            for key in ("pde", "robin")
        }

        csv_path = outdir / (
            f"POINTWISE_OUTER{outer:03d}.csv"
        )

        points.to_csv(
            csv_path,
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
                "expert": e,
                "budget": 42,
                "local_budget": n,
                "config": J.CFG,
                "outer": outer,
                "seed": SEED,
                "parent_checkpoint": str(
                    parent.relative_to(ROOT)
                ),
                "parent_sha256": PARENT_SHA,
                "original_B34_sha256": J.PARENT_SHA,
                "paired_release_sha256": J.DATA_SHA,
                "geometry_sha256": GEOMETRY_SHA,
                "local_anchor_gids": gids.tolist(),
                "local_spectral_anchors": n,
                "local_modal_anchors": n,
                "spectral_only_anchors": 0,
                "physics_gradient_enabled": False,
                "audit": r,
                "status": (
                    "LOCAL_SUPERVISED_NOT_FINAL_PINN"
                ),
            }, f)

        r["checkpoint"] = cp.name
        r["checkpoint_sha256"] = sha(cp)

        r["pointwise_csv"] = csv_path.name
        r["pointwise_sha256"] = sha(csv_path)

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
            "C2_LOCAL_STEP",
            "EXPERT", e,
            "OUTER", outer,
            "ITER", r["iterations"],
            "LOSS", loss,
            "SPEC", r["train_spectral"], "/", n,
            "MODE", r["train_modal"], "/", n,
            "POS", r["train_positive"], "/", n,
            "JOINT_POS", r["train_joint_positive"], "/", n,
            "OWNED_PASS", r["owned_joint_positive"],
            "/", r["n_owned"],
            "SPEC_MAX", r["spectral_max"],
            "MODE_MAX", r["modal_max"],
            "MARGIN_PASS", r["margin_pass"],
            "PHYS_NEG", r["phys_negative"],
            "PDE_RATIO", r["physics_ratio_to_parent"]["pde"],
            "ROBIN_RATIO", r["physics_ratio_to_parent"]["robin"],
            flush=True
        )

        return r

    model.train()

    initial = save_audit(0)

    expected_initial = (20, 27)[e]

    need(
        initial["train_joint_positive"] == expected_initial,
        "local parent replay mismatch"
    )

    need(
        initial["train_modal"] == n
        and initial["train_positive"] == n,
        "local parent mode/positivity mismatch"
    )

    print(
        "C2_LOCAL_PARENT_PASS", e,
        "LOCAL_JOINT", expected_initial, "/", n,
        flush=True
    )

    n_outer = 1 if args.smoke else 30

    if args.smoke or not initial["margin_pass"]:

        for outer in range(1, n_outer+1):

            optimizer.step(closure)

            r = save_audit(outer)

            if r["margin_pass"]:

                print(
                    "C2_LOCAL_MARGIN_PASS",
                    e, outer, flush=True
                )

                break

    best = min(history, key=rank)

    json_new(
        outdir / "RUN_MANIFEST.json",
        {
            "status": (
                "SMOKE_COMPLETE"
                if args.smoke
                else "LOCAL_SPECIALIZATION_COMPLETE"
            ),
            "expert": e,
            "trainer_sha256": sha(__file__),
            "geometry_sha256": GEOMETRY_SHA,
            "parent_sha256": PARENT_SHA,
            "original_B34_sha256": J.PARENT_SHA,
            "paired_release_sha256": J.DATA_SHA,
            "local_anchor_gids": gids.tolist(),
            "local_spectral_anchors": n,
            "local_modal_anchors": n,
            "global_unique_paired_budget": 42,
            "spectral_only_anchors": 0,
            "physics_gradient_enabled": False,
            "validation_labels_used": False,
            "reference_test_labels_used": False,
            "fixed_physics_sha256": sha(
                outdir / "FIXED_PHYSICS.npz"
            ),
            "history": history,
            "best": best,
            "final": history[-1],
        }
    )

    print(
        "C2_LOCAL_BEST",
        e, best["checkpoint"],
        "JOINT_POS", best["train_joint_positive"],
        "/", n,
        "MARGIN_PASS", best["margin_pass"],
        "SHA", best["checkpoint_sha256"],
        flush=True
    )

    print(
        "C2_LOCAL_SMOKE_PASS"
        if args.smoke
        else "C2_LOCAL_COMPLETE",
        e, flush=True
    )


if __name__ == "__main__":
    main()

