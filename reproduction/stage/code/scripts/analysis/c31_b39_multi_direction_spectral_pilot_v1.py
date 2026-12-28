#!/usr/bin/env python3

"""B39: short TRAIN-only multi-direction spectral optimization pilot."""

import argparse
import csv
import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path.cwd()

PROTOCOL = "C31_B39_MULTI_DIRECTION_SPECTRAL_PILOT_V1"

OUT = ROOT / "results/analysis" / PROTOCOL

B38_PATH = ROOT / (
    "code/scripts/analysis/"
    "c31_b38_guarded_spectral_pilot_fix1.py"
)

V69_PATH = ROOT / (
    "code/scripts/analysis/"
    "c31_v69_extra128_guard_audit_v1.py"
)

V69_ROOT = ROOT / (
    "results/analysis/"
    "C31_V69_EXTRA128_GUARD_AUDIT_V1"
)

N_STEPS = 12
STEP_NORM = 6.5e-4
FRACTIONS = tuple(2.0 ** (-k) for k in range(7))

THRESHOLD = .02
MARGIN_TARGET = .018
TOL = 1e-12


def need(ok, msg):
    if not ok:
        raise RuntimeError("B39_STOP: " + msg)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name, str(path)
    )

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module


B38 = load_module("c31_b39_b38", B38_PATH)
V69 = load_module("c31_b39_v69", V69_PATH)


def verify_sources():
    need(ROOT.name == "Part_III", "wrong repository")

    manifests = {}

    for method in ("guard", "protected"):

        folder = V69_ROOT / method

        summary = json.loads(
            (folder / "AUDIT_SUMMARY.json").read_text()
        )

        need(
            summary["status"] == "COMPLETE_DIAGNOSTIC_ONLY",
            "incomplete V69 audit"
        )

        need(
            summary["historical_replay_verified"],
            "V69 replay not verified"
        )

        need(
            summary["original_source_sha256"]
            == B38.sha(B38_PATH),
            "B38 source changed since V69"
        )

        need(
            summary["audit_source_sha256"]
            == B38.sha(V69_PATH),
            "V69 source changed"
        )

        need(
            B38.sha(folder / "RUN_MANIFEST.json")
            == summary["replay_manifest_sha256"],
            "V69 replay manifest integrity failure"
        )

        for name, expected in summary[
            "audit_file_sha256"
        ].items():

            need(
                B38.sha(folder / name) == expected,
                "V69 artifact changed: " + name
            )

        need(
            summary["baseline_pass"] == 110,
            "unexpected baseline pass count"
        )

        manifests[method] = summary

    return manifests


def preflight():

    need(not (OUT / "pilot").exists(), "output exists")

    manifests = verify_sources()

    B38.selftest()
    B38.preflight()

    _, _, b36, _, fixture = B38.load()

    extra = fixture[2]

    kr, ki, ref = V69.reference_columns(
        extra, b36.spectral
    )

    need(
        [kr, ki] == ["cr_ref", "ci_ref"],
        "reference schema changed"
    )

    xy = np.asarray([
        [float(r["Mach"]), float(r["alpha"])]
        for r in extra
    ])

    region = (
        (xy[:, 0] >= 1.3)
        & (xy[:, 1] >= .05)
        & (xy[:, 1] < .15)
    )

    need(region.any(), "empty protected region")

    print(
        "B39_PREFLIGHT_PASS",
        "EXTRA128", len(extra),
        "PROTECTED_REGION_N", int(region.sum()),
        "REF_COLUMNS", kr, ki,
        "B38_SHA", B38.sha(B38_PATH),
        "V69_SHA", B38.sha(V69_PATH),
        "STEPS", N_STEPS,
        flush=True
    )


def flatten(params, grads):

    return torch.cat([
        (
            torch.zeros_like(p)
            if g is None else g.detach()
        ).reshape(-1)
        for p, g in zip(params, grads)
    ])


def unit(g):

    n = float(torch.linalg.vector_norm(g).item())

    need(math.isfinite(n), "nonfinite gradient norm")

    if n <= 1e-14:
        return None

    return g / n


def direction_common(gradients):
    """
    Minimum-norm convex combination of normalized gradients.
    Enumerate active subsets of the small Gram matrix.
    """

    names = [
        name for name, g in gradients.items()
        if unit(g) is not None
    ]

    if not names:
        return None, {}

    vectors = [unit(gradients[n]) for n in names]

    n = len(vectors)

    gram = np.asarray([
        [
            float(torch.dot(a, b).item())
            for b in vectors
        ]
        for a in vectors
    ])

    best = None

    for k in range(1, n + 1):

        for ids in itertools.combinations(range(n), k):

            ids = list(ids)
            sub = gram[np.ix_(ids, ids)]

            mat = np.zeros((k + 1, k + 1))
            mat[:k, :k] = sub
            mat[:k, k] = 1.
            mat[k, :k] = 1.

            rhs = np.zeros(k + 1)
            rhs[k] = 1.

            sol = np.linalg.lstsq(
                mat, rhs, rcond=None
            )[0]

            if np.max(np.abs(mat @ sol - rhs)) > 1e-8:
                continue

            w = sol[:k]

            if np.min(w) < -1e-9:
                continue

            w = np.maximum(w, 0.)

            if w.sum() <= 0:
                continue

            w /= w.sum()

            full = np.zeros(n)
            full[ids] = w

            value = float(full @ gram @ full)

            if best is None or value < best[0]:
                best = (value, full)

    need(best is not None, "convex combination failed")

    weights = best[1]

    combined = torch.zeros_like(vectors[0])

    for w, g in zip(weights, vectors):
        combined.add_(g, alpha=float(w))

    d = unit(-combined)

    return d, {
        name: float(w)
        for name, w in zip(names, weights)
    }


def snapshot(model):

    return {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
    }


def apply_direction(params, direction, fraction):

    offset = 0

    with torch.no_grad():

        for p in params:

            n = p.numel()

            delta = direction[
                offset:offset + n
            ].view_as(p)

            p.add_(
                delta,
                alpha=STEP_NORM * fraction
            )

            offset += n

    need(offset == direction.numel(), "direction shape mismatch")


def continuous_metrics(err, region):

    out = V69.metrics(err)

    out["regional_mse"] = float(
        np.mean(err[region] ** 2)
    )

    out["margin_mse"] = float(
        np.mean(
            np.maximum(err - MARGIN_TARGET, 0.) ** 2
        )
    )

    return out


def measure(
    model, b36, extra, xy, ref, region, device
):

    with V69.diagnostic_context(model, device):

        pred = B38.eigenvalues(
            model, xy, device
        ).cpu().numpy()

        summary, mask, negative = b36.spectral(
            model, extra, device
        )

    err = (
        np.linalg.norm(pred - ref, axis=1)
        / np.linalg.norm(ref, axis=1)
    )

    need(
        np.isfinite(err).all(),
        "nonfinite spectral error"
    )

    ok = err < THRESHOLD

    need(
        np.array_equal(
            ok,
            np.asarray(mask, dtype=bool).reshape(-1)
        ),
        "spectral mask mismatch"
    )

    need(
        int(ok.sum()) == summary["spectral_pass"],
        "spectral count mismatch"
    )

    return {
        "extra128_pass": int(ok.sum()),
        "regional_pass": int(ok[region].sum()),
        **continuous_metrics(err, region),
    }, pred, err, ok


def spectral_gradients(
    model, params, xy, ref, region, device
):

    target = torch.as_tensor(
        ref, dtype=torch.float64, device=device
    )

    denominator = torch.linalg.vector_norm(
        target, dim=1
    )

    rmask = torch.as_tensor(
        region, dtype=torch.bool, device=device
    )

    with V69.diagnostic_context(model, device):

        with torch.enable_grad():

            pred = B38.eigenvalues(
                model, xy, device, with_grad=True
            )

            err = (
                torch.linalg.vector_norm(
                    pred - target, dim=1
                )
                / denominator
            )

            objectives = {
                "relative": err.square().mean(),
                "excess": torch.relu(
                    err - THRESHOLD
                ).square().mean(),
                "margin": torch.relu(
                    err - MARGIN_TARGET
                ).square().mean(),
                "regional": err[rmask].square().mean(),
            }

            grads = {}

            for i, (name, value) in enumerate(
                objectives.items()
            ):

                raw = torch.autograd.grad(
                    value,
                    params,
                    retain_graph=(
                        i < len(objectives) - 1
                    ),
                    allow_unused=True
                )

                grads[name] = flatten(params, raw)

    return grads


def compare_train(candidate, current):

    checks = {

        "extra128_not_worse_current":
            candidate["extra128_pass"]
            >= current["extra128_pass"],

        "relative_mse_not_worse":
            candidate["relative_mse"]
            <= current["relative_mse"] + TOL,

        "excess_mse_not_worse":
            candidate["excess_mse"]
            <= current["excess_mse"] + TOL,

        "regional_mse_not_worse":
            candidate["regional_mse"]
            <= current["regional_mse"] + TOL,

        "strict_spectral_improvement": (
            candidate["relative_mse"]
            < current["relative_mse"] - TOL

            or

            candidate["excess_mse"]
            < current["excess_mse"] - TOL
        ),
    }

    return checks


def selection_key(metrics):

    # Entirely TRAIN-only.
    return (
        -metrics["extra128_pass"],
        metrics["excess_mse"],
        metrics["relative_mse"],
        metrics["regional_mse"],
    )


def write_json(path, obj):

    with path.open("x") as f:
        json.dump(
            obj, f, indent=2,
            sort_keys=True,
            allow_nan=False
        )
        f.write("\n")


def write_csv(path, rows):

    need(bool(rows), "empty output CSV")

    keys = list(dict.fromkeys(
        k for row in rows for k in row
    ))

    with path.open("x", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=keys
        )

        writer.writeheader()
        writer.writerows(rows)


def run():

    manifests = verify_sources()

    target = OUT / "pilot"

    need(not target.exists(), "output exists")

    need(torch.cuda.is_available(), "GPU required")

    v68, v2, b36, b35, fixture = B38.load()

    anchors, val, extra, phys, vm, y, pref, sources, splits = fixture

    replay_ck, _ = v68.verify_replay(
        "pcgrad", splits
    )

    need(
        B38.sha(replay_ck) == B38.V3_PC_SHA,
        "B37 checkpoint changed"
    )

    torch.set_num_threads(1)

    torch.manual_seed(v2.SEED)
    np.random.seed(v2.SEED)
    torch.cuda.manual_seed_all(v2.SEED)

    rng = np.random.default_rng(v2.SEED)

    device = torch.device("cuda")

    # Exact initial B38 setup.
    baseline_model, mod = b36.get_model(
        b35, device
    )

    del baseline_model

    model, source_manifest = b36.load_existing_b35(
        b35, mod, "B35_A", sources, splits
    )

    model = model.to(
        device=device, dtype=torch.float64
    )

    need(
        source_manifest["checkpoint_sha256"]
        == v68.B35A_SHA,
        "B35-A checkpoint changed"
    )

    orig = b35.tensor_xy_c(anchors, device)

    yr, pr = b35.load_modes(anchors)

    pool = np.asarray([
        [float(r["Mach"]), float(r["alpha"])]
        for r in phys
    ], dtype=float)

    _, _, (fixed_xy, fixed_y) = b36.run_audit(
        b35, fixture, device, False
    )

    teacher_xy, teacher_sha = (
        B38.choose_unlabeled_teacher(phys)
    )

    teacher_coords = torch.as_tensor(
        teacher_xy,
        device=device,
        dtype=torch.float64
    )

    # Replay B37 step 1, exactly as B38.
    opt = torch.optim.Adam(
        model.parameters(), lr=B38.LR
    )

    model.train()

    losses, nneg = v2.losses_batch(
        model, mod, orig, pool, yr, pr,
        rng, device
    )

    params, gradsets = v2.source_gradients(
        model, losses
    )

    opt.zero_grad(set_to_none=True)

    v2.apply_gradients(
        model, params, gradsets, "pcgrad"
    )

    torch.nn.utils.clip_grad_norm_(
        params, max_norm=2.
    )

    opt.step()

    replay_state = torch.load(
        replay_ck,
        map_location="cpu",
        weights_only=False
    )["model"]

    diff = max(
        float(
            (p.detach().cpu() - replay_state[n])
            .abs().max()
        )
        for n, p in model.state_dict().items()
    )

    need(
        math.isfinite(diff) and diff <= 1e-14,
        "initial replay mismatch"
    )

    del opt, replay_state, losses, gradsets

    model.zero_grad(set_to_none=True)

    params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    teacher_c = B38.eigenvalues(
        model, teacher_coords, device
    ).detach().clone()

    def gate():

        return B38.training_gate(
            model, b36, mod,
            anchors, extra, yr, pr,
            fixed_xy, fixed_y,
            teacher_coords, teacher_c,
            device
        )

    base_gate = gate()

    dev0 = B38.dev_summary(
        model, b36, mod, fixture,
        fixed_xy, fixed_y, device
    )

    historical = json.loads(
        (
            V69_ROOT / "guard"
            / "RUN_MANIFEST.json"
        ).read_text()
    )["history"][0]

    need(
        V69.same(
            {
                "step": 1,
                "decision": "CERTIFIED_REPLAY",
                "train_gate": base_gate,
                "dev_only": dev0
            },
            historical
        ),
        "historical baseline mismatch"
    )

    kr, ki, ref = V69.reference_columns(
        extra, b36.spectral
    )

    need(
        [kr, ki] == ["cr_ref", "ci_ref"],
        "reference schema changed"
    )

    xy = np.asarray([
        [float(r["Mach"]), float(r["alpha"])]
        for r in extra
    ], dtype=np.float64)

    region = (
        (xy[:, 0] >= 1.3)
        & (xy[:, 1] >= .05)
        & (xy[:, 1] < .15)
    )

    need(region.any(), "empty protected region")

    def spectral():

        return measure(
            model, b36, extra, xy,
            ref, region, device
        )

    current, pred0, err0, ok0 = spectral()

    need(
        V69.same(
            V69.metrics(err0),
            manifests["guard"]["baseline_metrics"]
        ),
        "V69 baseline continuous metrics changed"
    )

    current_gate = base_gate

    history = [{
        "step": 0,
        "decision": "CERTIFIED_START",
        "train": current,
        "train_gate": base_gate,
        "dev_only": dev0,
    }]

    trials = []
    direction_rows = []

    accepted_count = 0

    print(
        "B39_START",
        "REPLAY_MAX_DIFF", diff,
        "REGIONAL_N", int(region.sum()),
        "TRAIN", current,
        "C11_DEV_ONLY", dev0,
        flush=True
    )

    for step in range(1, N_STEPS + 1):

        # Historical PCGrad batch direction.
        model.train()

        losses, nneg = v2.losses_batch(
            model, mod, orig, pool, yr, pr,
            rng, device
        )

        source_params, gradsets = (
            v2.source_gradients(model, losses)
        )

        model.zero_grad(set_to_none=True)

        v2.apply_gradients(
            model, source_params, gradsets,
            "pcgrad"
        )

        torch.nn.utils.clip_grad_norm_(
            source_params, max_norm=2.
        )

        g_pc = flatten(
            params, [p.grad for p in params]
        )

        del losses, gradsets

        # Full supervised spectral TRAIN gradients.
        grads = spectral_gradients(
            model, params, xy, ref,
            region, device
        )

        model.zero_grad(set_to_none=True)

        directions = {
            "pcgrad_control": unit(-g_pc),

            **{
                name: unit(-g)
                for name, g in grads.items()
            }
        }

        spectral_set = {
            k: grads[k]
            for k in (
                "relative", "excess", "regional"
            )
        }

        common_spectral, ws = direction_common(
            spectral_set
        )

        common_joint, wj = direction_common({
            **spectral_set,
            "pcgrad": g_pc,
        })

        directions["common_spectral"] = (
            common_spectral
        )

        directions["common_joint"] = common_joint

        model.eval()

        old_state = snapshot(model)

        best = None

        for name, direction in directions.items():

            if direction is None:
                continue

            slopes = {
                k: float(
                    STEP_NORM
                    * torch.dot(g, direction).item()
                )
                for k, g in {
                    **grads,
                    "pcgrad": g_pc
                }.items()
            }

            direction_rows.append({
                "step": step,
                "direction": name,
                **{
                    "slope_" + k: v
                    for k, v in slopes.items()
                },
                "weights": json.dumps(
                    ws if name == "common_spectral"
                    else wj if name == "common_joint"
                    else {}
                ),
            })

            for fraction in FRACTIONS:

                # Every proposal starts from the same state.
                model.load_state_dict(old_state)

                apply_direction(
                    params, direction, fraction
                )

                candidate, _, _, _ = spectral()

                checks = compare_train(
                    candidate, current
                )

                candidate_gate = None

                # Expensive physics/modal checks only
                # after passing the spectral prefilter.
                if all(checks.values()):

                    candidate_gate = gate()

                    checks.update(
                        B38.gate_checks(
                            candidate_gate,
                            base_gate,
                            False
                        )
                    )

                    checks[
                        "anchors_not_worse_current"
                    ] = (
                        candidate_gate["train34_pass"]
                        >= current_gate["train34_pass"]
                    )

                    need(
                        candidate_gate["extra128_pass"]
                        == candidate["extra128_pass"],
                        "spectral gate mismatch"
                    )

                passed = all(checks.values())

                row = {
                    "step": step,
                    "direction": name,
                    "fraction": fraction,
                    "eligible": int(passed),
                    "full_gate_evaluated": int(
                        candidate_gate is not None
                    ),
                    "failed_checks": ";".join(
                        k for k, v in checks.items()
                        if not v
                    ),
                    **candidate,
                }

                if candidate_gate is not None:

                    row.update({
                        "train34_pass":
                            candidate_gate["train34_pass"],

                        "modal34_pass":
                            candidate_gate["modal_train34_pass"],

                        "pde_mse":
                            candidate_gate["pde_mse"],

                        "robin_mse":
                            candidate_gate["robin_mse"],
                    })

                trials.append(row)

                if not passed:
                    continue

                key = selection_key(candidate)

                if best is None or key < best["key"]:

                    best = {
                        "key": key,
                        "name": name,
                        "fraction": fraction,
                        "metrics": candidate,
                        "gate": candidate_gate,
                    }

        # Commit exclusively according to TRAIN.
        model.load_state_dict(old_state)

        if best is None:

            decision = "NO_ADMISSIBLE_DIRECTION"
            chosen_name = None
            chosen_fraction = None

        else:

            chosen_name = best["name"]
            chosen_fraction = best["fraction"]

            apply_direction(
                params,
                directions[chosen_name],
                chosen_fraction
            )

            current, _, _, _ = spectral()

            current_gate = gate()

            need(
                V69.same(current, best["metrics"])
                and V69.same(
                    current_gate, best["gate"]
                ),
                "committed proposal mismatch"
            )

            accepted_count += 1

            decision = "ACCEPT_TRAIN_ONLY"

        del old_state

        # C11 labels never determine acceptance.
        dev = B38.dev_summary(
            model, b36, mod, fixture,
            fixed_xy, fixed_y, device
        )

        history.append({
            "step": step,
            "decision": decision,
            "direction": chosen_name,
            "fraction": chosen_fraction,
            "train": current,
            "train_gate": current_gate,
            "dev_only": dev,
        })

        print(
            "B39_STEP", step,
            "DECISION", decision,
            "DIRECTION", chosen_name,
            "FRACTION", chosen_fraction,
            "TRAIN", current,
            "C11_DEV_ONLY", dev,
            flush=True
        )

    final, pred1, err1, ok1 = spectral()

    target.mkdir(
        parents=True, exist_ok=False
    )

    write_csv(
        target / "ALL_PROPOSALS.csv",
        trials
    )

    write_csv(
        target / "DIRECTION_DIAGNOSTICS.csv",
        direction_rows
    )

    pointwise = []

    for j in range(128):

        pointwise.append({
            "point_id": j,
            "Mach": float(xy[j, 0]),
            "alpha": float(xy[j, 1]),
            "protected_region": int(region[j]),
            "cr_ref": float(ref[j, 0]),
            "ci_ref": float(ref[j, 1]),
            "cr_initial": float(pred0[j, 0]),
            "ci_initial": float(pred0[j, 1]),
            "cr_final": float(pred1[j, 0]),
            "ci_final": float(pred1[j, 1]),
            "error_initial": float(err0[j]),
            "error_final": float(err1[j]),
            "delta_error": float(err1[j] - err0[j]),
            "pass_initial": int(ok0[j]),
            "pass_final": int(ok1[j]),
        })

    write_csv(
        target / "EXTRA128_INITIAL_FINAL.csv",
        pointwise
    )

    checkpoint = None

    # Save only the final TRAIN-selected development state.
    if accepted_count > 0:

        ck = target / "checkpoint_final_train_only.pt"

        need(not ck.exists(), "checkpoint exists")

        torch.save({
            "model": {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
            },
            "protocol": PROTOCOL,
            "status": "DEVELOPMENT_CANDIDATE_ONLY",
            "starting_checkpoint_sha256":
                B38.V3_PC_SHA,
            "accepted_steps": accepted_count,
        }, ck)

        checkpoint = {
            "path": str(ck.relative_to(ROOT)),
            "sha256": B38.sha(ck),
        }

    manifest = {
        "protocol": PROTOCOL,
        "status": "COMPLETE_DEVELOPMENT_PILOT",
        "accepted_steps": accepted_count,
        "requested_steps": N_STEPS,
        "step_norm": STEP_NORM,
        "fractions": list(FRACTIONS),
        "spectral_threshold": THRESHOLD,
        "margin_target": MARGIN_TARGET,
        "comparison_tolerance": TOL,
        "protected_region": {
            "Mach_min": 1.3,
            "alpha_min": .05,
            "alpha_max_exclusive": .15,
            "n": int(region.sum()),
        },
        "source_sha256": {
            "b38": B38.sha(B38_PATH),
            "v69": B38.sha(V69_PATH),
            "b39": B38.sha(Path(__file__)),
            "b35a": v68.B35A_SHA,
            "b37": B38.V3_PC_SHA,
        },
        "partition_sha256": splits,
        "teacher_coordinate_sha256": teacher_sha,
        "initial": history[0],
        "final": history[-1],
        "history": history,
        "checkpoint": checkpoint,
        "artifact_sha256": {
            p.name: B38.sha(p)
            for p in target.iterdir()
            if p.is_file()
        },
        "limitations": (
            "TRAIN-only proposal selection. "
            "C11 repeatedly inspected development data. "
            "No V55 labels used for gradients or selection. "
            "Fixed sampled physical audits only. "
            "No final independent generalization claim. "
            "No baseline promotion."
        ),
    }

    write_json(
        target / "RUN_MANIFEST.json",
        manifest
    )

    print(
        "B39_COMPLETE",
        "ACCEPTED", accepted_count,
        "FINAL_TRAIN", final,
        "FINAL_C11_DEV", history[-1]["dev_only"],
        "CHECKPOINT", checkpoint,
        flush=True
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=("preflight", "pilot")
    )

    args = parser.parse_args()

    if args.action == "preflight":
        preflight()
    else:
        run()


if __name__ == "__main__":
    main()
