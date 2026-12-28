#!/usr/bin/env python3

"""B41: fixed-budget supervised spectral capacity diagnostic."""

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path.cwd()

PROTOCOL = "C31_B41_SPECTRAL_CAPACITY_DIAGNOSTIC_V1"

OUT = ROOT / "results/analysis" / PROTOCOL

PARENT = ROOT / (
    "results/analysis/"
    "C31_B39_MULTI_DIRECTION_SPECTRAL_PILOT_V1/pilot"
)

B39_PATH = ROOT / (
    "code/scripts/analysis/"
    "c31_b39_multi_direction_spectral_pilot_v1.py"
)

PARENT_SHA = (
    "23917044c88db6c4eee914f2d596771c"
    "75680dce4b77bf3360125ead1fd323dd"
)

VARIANTS = {
    "HEAD_LR2E5": ("head", 2e-5),
    "HEAD_LR1E4": ("head", 1e-4),
    "FULL_LR2E5": ("full", 2e-5),
    "FULL_LR1E4": ("full", 1e-4),
}

STEPS = (0, 10, 50, 100, 250, 500)


def need(ok, msg):
    if not ok:
        raise RuntimeError("B41_STOP: " + msg)


def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, str(path)
    )

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module


B39 = load_module("c31_b41_b39", B39_PATH)

B38 = B39.B38
V69 = B39.V69


def verify():

    need(ROOT.name == "Part_III", "wrong directory")

    manifest = json.loads(
        (PARENT / "RUN_MANIFEST.json").read_text()
    )

    need(
        manifest["status"] == "COMPLETE_DEVELOPMENT_PILOT",
        "invalid parent status"
    )

    need(
        B38.sha(B39_PATH)
        == manifest["source_sha256"]["b39"],
        "B39 source changed"
    )

    B39.verify_sources()

    for name, expected in manifest[
        "artifact_sha256"
    ].items():

        need(
            B38.sha(PARENT / name) == expected,
            "parent artifact changed: " + name
        )

    checkpoint = (
        PARENT / "checkpoint_final_train_only.pt"
    )

    need(
        B38.sha(checkpoint) == PARENT_SHA,
        "parent checkpoint changed"
    )

    v68, v2, b36, b35, fixture = B38.load()

    anchors, val, extra, phys, vm, y, pref, sources, splits = fixture

    need(
        (len(anchors), len(extra), len(val), len(phys), len(vm))
        == (34, 128, 1074, 4329, 229),
        "unexpected partition sizes"
    )

    need(
        splits == manifest["partition_sha256"],
        "partition mismatch"
    )

    train = list(anchors) + list(extra)

    def coords(rows):
        return {
            (float(r["Mach"]), float(r["alpha"]))
            for r in rows
        }

    need(
        len(coords(train)) == 162,
        "duplicated supervised TRAIN coordinates"
    )

    need(
        not coords(train).intersection(coords(val)),
        "TRAIN/C11 spectral validation overlap"
    )

    need(
        not coords(train).intersection(coords(vm)),
        "TRAIN/C11 modal validation overlap"
    )

    need(
        len({int(r["global_index"]) for r in train}) == 162,
        "duplicate TRAIN global index"
    )

    need(
        all(r["branch"] == "B" for r in train),
        "unexpected branch"
    )

    return checkpoint, manifest, v68, v2, b36, b35, fixture


def load_model(b36, b35, checkpoint, device):

    model, mod = b36.get_model(b35, device)

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False
    )["model"]

    model.load_state_dict(state, strict=True)

    model = model.to(
        device=device,
        dtype=torch.float64
    )

    model.eval()

    groups = {}

    for name, p in model.named_parameters():

        group = name.split(".")[0]

        groups[group] = (
            groups.get(group, 0) + p.numel()
        )

    need(
        groups == {
            "encoder": 67456,
            "spectral_head": 29186,
            "mode_head": 93282,
        },
        "model architecture changed: " + repr(groups)
    )

    return model, mod, groups


def preflight():

    checkpoint, manifest, v68, v2, b36, b35, fixture = verify()

    model, mod, groups = load_model(
        b36, b35, checkpoint,
        torch.device("cpu")
    )

    print("B41_MODEL_GROUPS", groups)

    print(
        "B41_DOMAIN",
        "M_MIN", model.M_min,
        "M_MAX", model.M_max,
        "ALPHA_MIN", model.alpha_min,
        "ALPHA_MAX", model.alpha_max,
        flush=True
    )

    print(
        "B41_PREFLIGHT_PASS",
        "PARENT", PARENT_SHA,
        "TRAIN", 162,
        "VARIANTS", VARIANTS,
        "AUDIT_STEPS", STEPS,
        flush=True
    )


def evaluate_spectral(model, rows, device):

    xy = np.asarray([
        [float(r["Mach"]), float(r["alpha"])]
        for r in rows
    ], dtype=np.float64)

    ref = np.asarray([
        [float(r["cr_ref"]), float(r["ci_ref"])]
        for r in rows
    ], dtype=np.float64)

    den = np.linalg.norm(ref, axis=1)

    need(np.all(den > 0), "invalid reference norm")

    pred = B38.eigenvalues(
        model, xy, device
    ).detach().cpu().numpy()

    err = np.linalg.norm(
        pred - ref, axis=1
    ) / den

    need(
        np.isfinite(err).all(),
        "nonfinite spectral error"
    )

    return {
        "n": len(rows),
        "pass": int((err < .02).sum()),
        "negative_ci": int((pred[:, 1] < 0).sum()),
        "zero_ci": int((pred[:, 1] == 0).sum()),
        "min_ci": float(pred[:, 1].min()),
        **V69.metrics(err),
    }


def run(variant):

    target = OUT / variant

    need(not target.exists(), "output already exists")

    checkpoint, parent, v68, v2, b36, b35, fixture = verify()

    anchors, val, extra, phys, vm, y, pref, sources, splits = fixture

    need(torch.cuda.is_available(), "GPU required")

    device = torch.device("cuda")

    torch.set_num_threads(1)
    torch.manual_seed(v2.SEED)
    np.random.seed(v2.SEED)
    torch.cuda.manual_seed_all(v2.SEED)

    model, mod, groups = load_model(
        b36, b35, checkpoint, device
    )

    yr, pr = b35.load_modes(anchors)

    _, _, (fixed_xy, fixed_y) = b36.run_audit(
        b35, fixture, device, False
    )

    phys_xy = np.asarray([
        [float(r["Mach"]), float(r["alpha"])]
        for r in phys
    ], dtype=np.float64)

    teacher_xy, teacher_sha = B38.choose_unlabeled_teacher(phys)

    teacher_c = B38.eigenvalues(
        model, teacher_xy, device
    ).detach().clone()

    scope, lr = VARIANTS[variant]

    prefixes = (
        ("spectral_head.",)
        if scope == "head"
        else ("encoder.", "spectral_head.")
    )

    initial = {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
    }

    trainable = []

    for name, p in model.named_parameters():

        active = name.startswith(prefixes)

        p.requires_grad_(active)

        if active:
            trainable.append(p)

    count = sum(p.numel() for p in trainable)

    need(
        count == (
            29186 if scope == "head" else 96642
        ),
        "wrong trainable parameter count"
    )

    M, A, cr_ref, ci_ref = b35.tensor_xy_c(
        list(anchors) + list(extra),
        device
    )

    M = M.to(dtype=torch.float64)
    A = A.to(dtype=torch.float64)
    cr_ref = cr_ref.to(dtype=torch.float64)
    ci_ref = ci_ref.to(dtype=torch.float64)

    den = cr_ref.square() + ci_ref.square()

    need(
        torch.isfinite(den).all().item()
        and (den > 0).all().item(),
        "invalid supervised references"
    )

    opt = torch.optim.Adam(
        trainable,
        lr=lr
    )

    history = []

    def audit(step):

        # No audit result changes the optimizer, its LR,
        # the training budget, or checkpoint selection.
        a = evaluate_spectral(
            model, anchors, device
        )

        e = evaluate_spectral(
            model, extra, device
        )

        t = evaluate_spectral(
            model,
            list(anchors) + list(extra),
            device
        )

        gate = B38.training_gate(
            model, b36, mod,
            anchors, extra,
            yr, pr,
            fixed_xy, fixed_y,
            teacher_xy, teacher_c,
            device
        )

        dev = B38.dev_summary(
            model, b36, mod, fixture,
            fixed_xy, fixed_y, device
        )

        c_phys = B38.eigenvalues(
            model, phys_xy, device
        )

        frozen_unchanged = all(
            torch.equal(
                p.detach().cpu(),
                initial[name]
            )
            for name, p in model.named_parameters()
            if not p.requires_grad
        )

        need(
            frozen_unchanged,
            "frozen parameters changed"
        )

        result = {
            "step": step,
            "anchors34": a,
            "extra128": e,
            "train162": t,
            "train_gate": gate,
            "dev_only": dev,
            "phys4329": {
                "negative_ci": int(
                    (c_phys[:, 1] < 0).sum().item()
                ),
                "zero_ci": int(
                    (c_phys[:, 1] == 0).sum().item()
                ),
                "min_ci": float(
                    c_phys[:, 1].min().item()
                ),
            },
            "frozen_parameters_unchanged": frozen_unchanged,
        }

        history.append(result)

        print(
            "B41_AUDIT", variant,
            json.dumps(result, allow_nan=False),
            flush=True
        )

        if step == 0:

            need(
                V69.same(
                    dev,
                    parent["final"]["dev_only"]
                ),
                "parent dev replay mismatch"
            )

            need(
                a["pass"] == 26
                and e["pass"] == 110,
                "parent TRAIN replay mismatch"
            )

    print(
        "B41_START", variant,
        "TRAINABLE", count,
        "LR", lr,
        "PARENT_SHA", PARENT_SHA,
        flush=True
    )

    audit(0)

    for step in range(1, STEPS[-1] + 1):

        model.train()

        opt.zero_grad(set_to_none=True)

        cr, ci = model.eigenvalue(M, A)

        loss = (
            (
                (cr-cr_ref).square()
                + (ci-ci_ref).square()
            ) / den
        ).mean()

        need(
            torch.isfinite(loss).item(),
            "nonfinite spectral loss"
        )

        loss.backward()

        need(
            all(
                p.grad is not None
                and torch.isfinite(p.grad).all().item()
                for p in trainable
            ),
            "invalid supervised gradient"
        )

        opt.step()

        if step in STEPS:

            model.eval()

            audit(step)

    need(
        [h["step"] for h in history] == list(STEPS),
        "incomplete audit history"
    )

    target.mkdir(parents=True, exist_ok=False)

    # Fixed terminal state only.
    # No C11-selected or TEST-selected checkpoint.
    ck = target / "checkpoint_step500.pt"

    torch.save({
        "model": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        },
        "protocol": PROTOCOL,
        "variant": variant,
        "step": 500,
        "status": "SPECTRAL_DIAGNOSTIC_ONLY",
        "parent_sha256": PARENT_SHA,
    }, ck)

    manifest = {
        "protocol": PROTOCOL,
        "status": "COMPLETE_SPECTRAL_DIAGNOSTIC",
        "variant": variant,
        "parent_sha256": PARENT_SHA,
        "source_sha256": B38.sha(Path(__file__)),
        "b39_source_sha256": B38.sha(B39_PATH),
        "model_source_sha256": B38.sha(
            ROOT / "code/models/global_kh_pinn.py"
        ),
        "partition_sha256": splits,
        "teacher_coordinate_sha256": teacher_sha,
        "trainable_parameters": count,
        "scope": scope,
        "lr": lr,
        "optimizer": "Adam",
        "training_steps": 500,
        "training_batch": 162,
        "loss": "mean squared relative complex spectral error",
        "history": history,
        "checkpoint_sha256": B38.sha(ck),
        "limitations": (
            "Spectral capacity diagnostic only. "
            "Physics and modal supervision excluded from gradients. "
            "C11 development metrics reported at fixed steps. "
            "No V55 TEST labels used in optimization. "
            "No model promotion."
        ),
    }

    with (target / "RUN_MANIFEST.json").open("x") as f:

        json.dump(
            manifest, f,
            indent=2,
            sort_keys=True,
            allow_nan=False
        )

    print(
        "B41_COMPLETE",
        variant,
        "FINAL_TRAIN", history[-1]["train162"],
        "FINAL_DEV", history[-1]["dev_only"],
        "CHECKPOINT_SHA", manifest["checkpoint_sha256"],
        flush=True
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=("preflight", "run")
    )

    parser.add_argument(
        "--variant",
        choices=list(VARIANTS)
    )

    args = parser.parse_args()

    if args.action == "preflight":
        preflight()

    else:
        need(args.variant is not None, "missing variant")
        run(args.variant)


if __name__ == "__main__":
    main()
