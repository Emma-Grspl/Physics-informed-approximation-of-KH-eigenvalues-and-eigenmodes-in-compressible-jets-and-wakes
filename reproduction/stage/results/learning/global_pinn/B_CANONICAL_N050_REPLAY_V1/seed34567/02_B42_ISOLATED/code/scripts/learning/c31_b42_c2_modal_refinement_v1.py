#!/usr/bin/env python3

"""Modal-only refinement of the three independent B42-C2 seeds."""

from pathlib import Path
import argparse
import ast
import hashlib
import importlib.util
import json
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

BASE = ROOT / "results/learning/global_pinn"
AN = ROOT / "results/analysis"

ROB = BASE / "C31_B42_C2_FULL_SEED_ROBUSTNESS_V1"
RUN = BASE / "C31_B42_C2_MODAL_REFINEMENT_V1"

FREEZE = AN / "C31_B42_C2_BASELINE_V55_FREEZE_V1"

SEEDS = (34567, 12345, 54321)

SCHEDULE = (
    (.01, .01),
    (.03, .02),
    (.10, .03),
    (.30, .05),
)

BUDGET = {
    "spectral": 42,
    "modal": 42,
    "unique_coordinates": 42,
    "spectral_only": 0,
}

EXPECTED_PARENT = {
    34567: "fd4746aa2ad12454c20b9dcc1ef01efb2ff0142bdba431adca56ae28f0dd228b",
    12345: "21ed2d640954a57b9cda81aeda249ea32d4f2b4a40aae5828decac1e04eb8cf8",
    54321: "c680d617de243d20d05e480843f201973be7eeb058e1af3cdce5ba2349f6747d",
}


def need(ok, msg):

    if not bool(ok):
        raise RuntimeError("C2_MODAL_STOP: " + msg)


def sha(p):

    h = hashlib.sha256()

    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)

    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):

    with Path(p).open("x") as f:
        json.dump(d, f, indent=2, allow_nan=False)
        f.write("\n")


def rel(p):
    return str(Path(p).relative_to(ROOT))


def load(p):

    spec = importlib.util.spec_from_file_location(
        "modal_local", str(p)
    )

    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)

    return m


def describe(x):

    x = np.asarray(x)

    need(np.isfinite(x).all(), "nonfinite diagnostic")

    return {
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p95": float(np.quantile(x, .95)),
        "max": float(x.max()),
    }


def paths(seed):

    if seed == 34567:

        base = BASE

        source = ROOT / "code/scripts/learning"

        ref = AN / "C31_B42_C2_DIRECT_REF2000_V2"

        evaluator = ROOT / (
            "code/scripts/analysis/"
            "c31_b42_c2_direct_ref2000_v2.py"
        )

    else:

        base = ROB / f"seed{seed}"
        source = base / "scripts"
        ref = base / "09_REF2000"

        evaluator = source / (
            "c31_b42_c2_direct_ref2000_v2.py"
        )

        m = read(base / "PIPELINE_MANIFEST.json")

        need(m["status"] == "FULL_PIPELINE_COMPLETE",
             "incomplete original pipeline")

        need(m["budget"] == BUDGET,
             "original budget changed")

        need(
            m["historical_weights_used_for_training"] is False
            and m["reference_labels_used_for_training"] is False,
            "invalid training provenance"
        )

        for p, digest in m["adapted_sources_sha256"].items():
            need(sha(ROOT / p) == digest,
                 "adapted source changed")

    selection_path = ref / "CANDIDATE_SELECTION.json"

    s = read(selection_path)

    cp = ROOT / s["checkpoint"]

    need(
        sha(cp) == s["checkpoint_sha256"]
        == EXPECTED_PARENT[seed],
        "wrong modal refinement parent"
    )

    mp = ROOT / s["physics_manifest"]

    need(
        sha(mp) == s["physics_manifest_sha256"],
        "original physics manifest changed"
    )

    pm = read(mp)

    need(pm["supervision"] == BUDGET,
         "wrong original supervision")

    need(
        pm["validation_labels_used"] is False
        and pm["reference_test_labels_used"] is False,
        "forbidden supervision"
    )

    for p, digest in pm["source_sha256"].items():
        need(sha(ROOT / p) == digest,
             "physics source changed")

    return (
        base, source, evaluator,
        selection_path, s, cp, mp
    )


def make_evaluator(source, destination, out, block):

    tree = ast.parse(source.read_text())

    assignments = [
        n for n in tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "OUT"
            for t in n.targets
        )
    ]

    need(len(assignments) == 1,
         "evaluator OUT not unique")

    assignments[0].value = ast.parse(
        f"Path({str(out)!r})", mode="eval"
    ).body

    guards = {
        "wrong selected block":
            f"s['selected_block'] == {block}",
        "wrong block":
            f"ck['block'] == {block}",
    }

    for message, condition in guards.items():

        hits = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "need"
            and len(n.args) >= 2
            and isinstance(n.args[1], ast.Constant)
            and n.args[1].value == message
        ]

        need(len(hits) == 1,
             "unexpected evaluator guard: " + message)

        hits[0].args[0] = ast.parse(
            condition, mode="eval"
        ).body

    ast.fix_missing_locations(tree)

    text = ast.unparse(tree) + "\n"

    compile(text, str(destination), "exec")

    for marker in (
        "historical metric replay mismatch",
        "B34_V57_POINTWISE_REPLAY_PASS",
        "C2_LOCKED_TRAIN_REPLAY_PASS",
    ):

        need(marker in text,
             "historical replay guard lost")

    with destination.open("x") as f:
        f.write(text)


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--seed", type=int,
        choices=SEEDS, required=True
    )

    ap.add_argument(
        "--smoke", action="store_true"
    )

    args = ap.parse_args()

    seed = args.seed

    torch.set_num_threads(1)
    torch.manual_seed(seed)

    if not args.smoke:
        need(torch.cuda.is_available(),
             "CUDA unavailable")

    device = torch.device(
        "cpu" if args.smoke else "cuda"
    )

    base, source, evaluator, old_sp, s, parent, old_mp = (
        paths(seed)
    )

    local_source = source / (
        "c31_b42_atlas_c2_local_v1.py"
    )

    L = load(local_source)
    J = L.J

    A, C, P, y, gids, X, original, _, part = (
        L.load_atlas()
    )

    need(A.shape == (42, 2), "wrong TRAIN geometry")
    need(P.shape == (42, 376), "wrong modal shape")
    need(X.shape == (4201, 2), "wrong physics pool")

    out = RUN / (
        f"seed{seed}" + ("_smoke" if args.smoke else "")
    )

    need(not out.exists(), "output already exists")

    ck = torch.load(
        parent,
        map_location="cpu",
        weights_only=False
    )

    need(ck["budget"] == 42, "wrong parent budget")
    need(ck["n_experts"] == 2, "wrong atlas size")

    need(
        ck["spectral_anchors"] == ck["modal_anchors"] == 42
        and ck["spectral_only_anchors"] == 0,
        "wrong parent supervision"
    )

    need(
        ck["geometry_sha256"] == L.GEOMETRY_SHA
        and ck["paired_release_sha256"] == J.DATA_SHA
        and ck["original_B34_sha256"] == J.PARENT_SHA,
        "wrong parent provenance"
    )

    need(
        sha(original) == J.PARENT_SHA,
        "wrong seed-specific B34 checkpoint"
    )

    models = []
    params = []
    frozen = []
    local = []

    def T(x):
        return J.T(x, device)

    for e in (0, 1):

        model = J.make_model(original, device)

        model.load_state_dict(
            ck["models"][f"expert_{e}"],
            strict=True
        )

        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("mode_head."))

        trainable = [
            p for p in model.parameters()
            if p.requires_grad
        ]

        need(
            sum(p.numel() for p in trainable) == 93282,
            "unexpected modal parameter count"
        )

        need(
            sum(p.numel() for p in model.parameters())
            == 189924,
            "unexpected model size"
        )

        models.append(model)
        params.extend(trainable)

        frozen.append({
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if not p.requires_grad
        })

        am = part[f"anchor_mask_{e}"]
        xm = part[f"physics_mask_{e}"]
        owner = part["physics_owner"] == e

        local_dir = (
            base / "C31_B42_ATLAS_C2_V1"
            / f"EXPERT_{e}"
        )

        lm = read(local_dir / "RUN_MANIFEST.json")

        fp = local_dir / "FIXED_PHYSICS.npz"

        need(sha(fp) == lm["fixed_physics_sha256"],
             "fixed local audit changed")

        with np.load(fp, allow_pickle=False) as z:
            fixed_xy = z["xy"].copy()
            fixed_y = z["y"].copy()

        local.append({
            "A": A[am],
            "C": C[am],
            "P": P[am],
            "gids": gids[am],
            "X": X[xm],
            "owned_X": X[owner],
            "fixed_xy": fixed_xy,
            "fixed_y": fixed_y,
            "ma": T(A[am, 0:1]),
            "aa": T(A[am, 1:2]),
            "pr": T(P[am].real),
            "pi": T(P[am].imag),
            "norm": T(
                np.sum(np.abs(P[am])**2, axis=1)
            ).clamp_min(1e-30),
        })

    need(
        sum(p.numel() for p in params) == 186564,
        "wrong joint modal parameter count"
    )

    old_phys = old_mp.parent

    b34_file = old_phys / "B34_PHYSICS_BASELINE.json"
    b34 = read(b34_file)

    need(
        b34["original_B34_sha256"] == J.PARENT_SHA,
        "B34 physics provenance mismatch"
    )

    normalizer = b34["global"]

    need(
        all(normalizer[k] > 0 for k in ("pde", "robin")),
        "invalid B34 normalizer"
    )

    fixed_global = J.RUN / (
        "W_A42_steps2000/FIXED_PHYSICS.npz"
    )

    with np.load(fixed_global, allow_pickle=False) as z:
        global_xy = z["xy"].copy()
        global_y = z["y"].copy()

    Q = X[
        part["physics_mask_0"]
        & part["physics_mask_1"]
    ]

    need(len(Q) == 1989, "wrong overlap")

    ai = np.random.default_rng(20261125).choice(
        len(Q), size=64, replace=False
    )

    Qa = Q[ai]

    train_overlap = np.setdiff1d(
        np.arange(len(Q)), ai
    )

    def predict_c(model, q):

        result = []

        with torch.no_grad():

            for i in range(0, len(q), 512):

                b = q[i:i+512]

                cr, ci = model.eigenvalue(
                    T(b[:, 0:1]), T(b[:, 1:2])
                )

                result.append(
                    cr.cpu().numpy().reshape(-1)
                    + 1j*ci.cpu().numpy().reshape(-1)
                )

        return np.concatenate(result)

    spectral_probe = np.vstack([A, X])

    initial_c = [
        predict_c(model, spectral_probe)
        for model in models
    ]

    def frozen_guard():

        for e, model in enumerate(models):

            named = dict(model.named_parameters())

            for name, p in frozen[e].items():

                need(
                    torch.equal(named[name].detach(), p),
                    "frozen weight modified: " + name
                )

            c = predict_c(model, spectral_probe)

            need(
                np.array_equal(c, initial_c[e]),
                "spectral predictions changed"
            )

    frozen_guard()

    def modal_sq(e):

        d = local[e]

        pr, pi = J.predict_modes(
            models[e], d["ma"], d["aa"], y, device
        )

        return (
            (pr-d["pr"]).square()
            + (pi-d["pi"]).square()
        ).sum(dim=1) / d["norm"]

    def anchor_loss():

        losses = []

        for e in (0, 1):

            q = modal_sq(e) / .045**2

            v = torch.relu(q-1.).square()

            losses.append(
                .1*q.mean()
                + v.mean()
                + v.max()
            )

        return .5*sum(losses)

    def anchor_guard():

        with torch.no_grad():

            for e in (0, 1):

                v = modal_sq(e)

                if not (
                    torch.isfinite(v).all().item()
                    and (v < .05**2).all().item()
                ):
                    return False

        return True

    def overlap_loss(q, yy):

        pr0, pi0 = J.predict_modes(
            models[0],
            T(q[:, 0:1]), T(q[:, 1:2]),
            yy, device
        )

        pr1, pi1 = J.predict_modes(
            models[1],
            T(q[:, 0:1]), T(q[:, 1:2]),
            yy, device
        )

        n0 = (
            pr0.square()+pi0.square()
        ).sum(dim=1).clamp_min(1e-30).sqrt()

        n1 = (
            pr1.square()+pi1.square()
        ).sum(dim=1).clamp_min(1e-30).sqrt()

        norm = (.5*(n0+n1)).square()

        v = (
            (pr0-pr1).square()
            + (pi0-pi1).square()
        ).sum(dim=1) / norm / .05**2

        return v.mean() + .1*v.max()

    def objective(samples, qm, ym, weights):

        wp, wo = weights

        physical = []

        for e in (0, 1):

            xy, yy = samples[e]

            terms = J.physics_terms(
                models[e], xy, yy, device
            )

            physical.append(sum(
                terms[k] / normalizer[k]
                for k in ("pde", "robin")
            ))

        return (
            anchor_loss()
            + wp*.5*sum(physical)
            + wo*overlap_loss(qm, ym)
        )

    def predict_p(model, q):

        modes = []

        with torch.no_grad():

            for i in range(0, len(q), 8):

                b = q[i:i+8]

                pr, pi = J.predict_modes(
                    model,
                    T(b[:, 0:1]), T(b[:, 1:2]),
                    y, device
                )

                modes.append(
                    pr.cpu().numpy()
                    + 1j*pi.cpu().numpy()
                )

        return np.concatenate(modes, axis=0)

    def routed_physics():

        result = {"pde": 0., "robin": 0.}

        owner = (global_xy[:, 1] > .1).astype(int)

        for e in (0, 1):

            mask = owner == e

            if not mask.any():
                continue

            with torch.enable_grad():

                terms = J.physics_terms(
                    models[e],
                    global_xy[mask],
                    global_y[mask],
                    device
                )

            for k in result:

                result[k] += (
                    mask.mean()
                    * float(terms[k].detach().item())
                )

        return result

    def audit():

        frozen_guard()

        records = []

        for e in (0, 1):

            d = local[e]

            r, _ = J.audit(
                models[e],
                d["A"], d["C"], d["P"], y,
                d["gids"], d["X"],
                d["fixed_xy"], d["fixed_y"],
                device
            )

            records.append(r)

        p0 = predict_p(models[0], Qa)
        p1 = predict_p(models[1], Qa)

        norm = .5*(
            np.linalg.norm(p0, axis=1)
            + np.linalg.norm(p1, axis=1)
        )

        phase = np.angle(
            np.sum(np.conj(p0)*p1, axis=1)
        )

        direct = np.linalg.norm(
            p0-p1, axis=1
        ) / norm

        aligned = np.linalg.norm(
            p0-p1*np.exp(-1j*phase[:, None]),
            axis=1
        ) / norm

        phys = routed_physics()

        ratios = {
            k: phys[k]/normalizer[k]
            for k in phys
        }

        all_train = (
            [r["train_joint_positive"] for r in records]
            == [21, 27]
        )

        need(all_train, "TRAIN guard violated")

        positive = all(
            r["phys_negative"] == 0
            for r in records
        )

        # Spectral interface and positivity diagnostics
        # are unchanged because the spectrum is frozen.

        record = {
            "local": records,
            "all_local_pass": all_train,
            "overlap_modal_aligned": describe(aligned),
            "overlap_modal_direct": describe(direct),
            "routed_fixed_physics": phys,
            "routed_physics_ratio_B34": ratios,
            "frozen_spectrum": True,
            "physics_gate_pass": (
                positive
                and s["selection_audit"]["routed_nonpositive"] == 0
                and s["selection_audit"]["overlap_sign_disagreement"] == 0
                and s["selection_audit"]["exact_cut_spectral"]["max"] < .02
                and aligned.max() < .05
                and all(v <= 1. for v in ratios.values())
            ),
        }

        # Convert any NumPy boolean to Python bool.
        record["physics_gate_pass"] = bool(
            record["physics_gate_pass"]
        )

        return record

    need(anchor_guard(), "initial modal guard failed")

    out.mkdir(parents=True, exist_ok=False)

    history = []

    def save(block, phase, accepted, scale):

        r = audit()

        r.update({
            "block": block,
            "phase": phase,
            "accepted": accepted,
            "backtracking_scale": scale,
        })

        if accepted:

            cp = out / f"checkpoint_block{block:03d}.pt"

            payload = dict(ck)

            payload.update({
                "models": {
                    f"expert_{e}": models[e].state_dict()
                    for e in (0, 1)
                },
                "block": block,
                "seed": seed,
                "modal_refinement_parent_sha256": sha(parent),
                "spectral_parameters_frozen": True,
                "status": "MODAL_REFINEMENT_CANDIDATE",
            })

            with cp.open("xb") as f:
                torch.save(payload, f)

            r["checkpoint"] = cp.name
            r["checkpoint_sha256"] = sha(cp)

        history.append(r)

        with (out / "HISTORY.jsonl").open("a") as f:
            f.write(json.dumps(r, allow_nan=False) + "\n")

        print(
            "C2_MODAL_BLOCK",
            seed, block,
            "ACCEPTED", accepted,
            "SCALE", scale,
            "PDE_RATIO", r["routed_physics_ratio_B34"]["pde"],
            "ROBIN_RATIO", r["routed_physics_ratio_B34"]["robin"],
            "OVERLAP_MODE_MAX", r["overlap_modal_aligned"]["max"],
            "PHYSICS_GATE", r["physics_gate_pass"],
            flush=True
        )

        return r

    initial = save(0, 0, True, 0.)

    # Replay the exact physical audit of the parent.

    for k in ("pde", "robin"):

        need(
            np.isclose(
                initial["routed_fixed_physics"][k],
                s["selection_audit"]["routed_fixed_physics"][k],
                rtol=1e-6, atol=1e-10
            ),
            "initial routed physics replay mismatch: " + k
        )

    print("C2_MODAL_PARENT_REPLAY_PASS", seed, flush=True)

    rng = np.random.default_rng(seed)

    block = 0

    for phase, weights in enumerate(
        SCHEDULE[:1] if args.smoke else SCHEDULE, 1
    ):

        for _ in range(1 if args.smoke else 5):

            block += 1

            samples = []

            for d in local:

                xy0, yy0 = J.sample_physics(d["X"], rng)

                xy1, yy1 = J.sample_physics(
                    d["owned_X"], rng
                )

                samples.append((
                    np.vstack([xy0, xy1]),
                    np.concatenate([yy0, yy1])
                ))

            qm = Q[rng.choice(
                train_overlap, size=32, replace=False
            )]

            ym = y[np.sort(rng.choice(
                len(y), size=64, replace=False
            ))]

            old = [p.detach().clone() for p in params]

            opt = torch.optim.LBFGS(
                params,
                lr=1.,
                max_iter=2 if args.smoke else 30,
                max_eval=6 if args.smoke else 50,
                history_size=20,
                tolerance_grad=1e-10,
                tolerance_change=1e-13,
                line_search_fn="strong_wolfe"
            )

            def closure():

                opt.zero_grad(set_to_none=True)

                loss = objective(samples, qm, ym, weights)

                need(torch.isfinite(loss).item(),
                     "nonfinite objective")

                loss.backward()

                need(
                    all(
                        p.grad is not None
                        and torch.isfinite(p.grad).all().item()
                        for p in params
                    ),
                    "invalid modal gradient"
                )

                return loss

            old_loss = float(
                objective(samples, qm, ym, weights)
                .detach().item()
            )

            opt.step(closure)

            proposal = [
                p.detach().clone() for p in params
            ]

            accepted = False
            accepted_scale = 0.

            for scale in (
                1., .5, .25, .125,
                .0625, .03125, .015625
            ):

                with torch.no_grad():

                    for p, a, b in zip(params, old, proposal):
                        p.copy_(a+scale*(b-a))

                if not anchor_guard():
                    continue

                value = float(
                    objective(samples, qm, ym, weights)
                    .detach().item()
                )

                if np.isfinite(value) and value < old_loss:

                    accepted = True
                    accepted_scale = scale
                    break

            if not accepted:

                with torch.no_grad():

                    for p, a in zip(params, old):
                        p.copy_(a)

            need(anchor_guard(), "modal guard failed")

            save(block, phase, accepted, accepted_scale)

            del opt, old, proposal

    # Selection exclusively on TRAIN and physical audits.
    # No REF2000 file has been opened by this trainer.

    candidates = [
        r for r in history
        if r["accepted"]
        and r["all_local_pass"]
        and r["overlap_modal_aligned"]["max"] < .05
    ]

    need(bool(candidates), "no admissible candidate")

    def rank(r):

        ratios = r["routed_physics_ratio_B34"]

        return (
            -int(r["physics_gate_pass"]),
            max(ratios.values()),
            sum(ratios.values()),
            r["overlap_modal_aligned"]["max"],
            r["block"],
        )

    selected = min(candidates, key=rank)

    manifest = {
        "status": (
            "SMOKE_COMPLETE"
            if args.smoke
            else "MODAL_REFINEMENT_COMPLETE"
        ),
        "seed": seed,
        "supervision": BUDGET,
        "parent_checkpoint_sha256": sha(parent),
        "source_selection_sha256": sha(old_sp),
        "source_physics_manifest_sha256": sha(old_mp),
        "trainer_sha256": sha(__file__),
        "local_source_sha256": sha(local_source),
        "spectral_parameters_frozen": True,
        "spectral_predictions_replayed": True,
        "validation_labels_used": False,
        "reference_test_labels_used": False,
        "schedule": SCHEDULE,
        "history": history,
        "selected": selected,
    }

    mp = out / "RUN_MANIFEST.json"

    write(mp, manifest)

    print(
        "C2_MODAL_SELECTED",
        seed, selected["block"],
        "PHYSICS_GATE", selected["physics_gate_pass"],
        "SHA", selected["checkpoint_sha256"],
        flush=True
    )

    if args.smoke:

        print("C2_MODAL_SMOKE_PASS", seed, flush=True)
        return

    # Lock before evaluating REF2000.

    ref = out / "REF2000"
    ref.mkdir()

    cp = out / selected["checkpoint"]

    selection = dict(s)

    selection.update({
        "status": "CANDIDATE_LOCKED_BEFORE_REF2000",
        "seed": seed,
        "selected_block": selected["block"],
        "checkpoint": rel(cp),
        "checkpoint_sha256": sha(cp),
        "physics_manifest": rel(mp),
        "physics_manifest_sha256": sha(mp),
        "selection_audit": selected,
        "physics_gate_pass": selected["physics_gate_pass"],
        "fallback_used": not selected["physics_gate_pass"],
        "selection_uses_reference_test_labels": False,
        "modal_refinement": True,
    })

    write(
        ref / "CANDIDATE_SELECTION.json",
        selection
    )

    dest = out / "evaluate_ref2000.py"

    make_evaluator(
        evaluator, dest, ref, selected["block"]
    )

    print("C2_MODAL_CANDIDATE_LOCKED", seed, flush=True)

    subprocess.run(
        [sys.executable, "-B", str(dest)],
        cwd=ROOT, check=True
    )

    summary = read(ref / "RESULTS/RUN_SUMMARY.json")

    need(
        summary["checkpoint_sha256"] == sha(cp),
        "evaluated wrong checkpoint"
    )

    need(summary["supervision"] == BUDGET,
         "reference budget changed")

    need(
        summary["historical_B34_replay_pass"],
        "historical evaluation mismatch"
    )

    for name, digest in summary["artifacts_sha256"].items():

        need(
            sha(ref / "RESULTS" / name) == digest,
            "reference artifact changed"
        )

    count = summary["overall"]["joint_positive_pass"]

    write(
        out / "FINAL_MANIFEST.json",
        {
            "status": "MODAL_REFINEMENT_REF2000_COMPLETE",
            "seed": seed,
            "selected_checkpoint_sha256": sha(cp),
            "selected_block": selected["block"],
            "joint_positive_count": count,
            "strict_99_pass": count >= 1981,
            "physics_gate_pass": selected["physics_gate_pass"],
            "spectral_weights_frozen": True,
            "reference_summary_sha256": sha(
                ref / "RESULTS/RUN_SUMMARY.json"
            ),
            "evaluator_sha256": sha(dest),
        }
    )

    print(
        "C2_MODAL_COMPLETE",
        seed, count, "/2000",
        "PHYSICS_GATE", selected["physics_gate_pass"],
        flush=True
    )


if __name__ == "__main__":
    main()

