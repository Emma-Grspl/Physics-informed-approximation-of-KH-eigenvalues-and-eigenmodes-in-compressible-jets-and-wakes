#!/usr/bin/env python3

"""Joint C2 physics restoration.

Strict budget: 42 unique paired classical anchors.
No additional classical spectral or modal supervision.
Joint optimization with anchor-preserving backtracking.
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

LOCAL = BASE / "C31_B42_ATLAS_C2_V1"
RUN = BASE / "C31_B42_ATLAS_C2_PHYSICS_V1"

SOURCE = ROOT / (
    "code/scripts/learning/"
    "c31_b42_atlas_c2_local_v1.py"
)

spec = importlib.util.spec_from_file_location(
    "c2_local", str(SOURCE)
)

L = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = L
spec.loader.exec_module(L)

J = L.J

PARENT_SHA = (
    "504037841f066cb0ee2780f358f924a1ec"
    "602f553e3ea1feb2373bbeb69d85be",
    "f85e1121428186b4f6cd20a498b464bc3"
    "e3d084a2ae9a154f85f63470a7db430",
)

PARENT_FILES = (
    "checkpoint_outer014.pt",
    "checkpoint_outer011.pt",
)

SCHEDULE = (
    (0.001, 0.01, 0.003),
    (0.003, 0.02, 0.006),
    (0.010, 0.03, 0.010),
    (0.030, 0.05, 0.020),
)

SPEC_TARGET = .018
MODE_TARGET = .045
POS_SCALE = 1e-4
TAU = .10

SEED = 34567


def need(ok, msg):

    if not bool(ok):
        raise RuntimeError("C2_PHYS_STOP: " + msg)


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


def describe(v):

    v = np.asarray(v)

    need(np.isfinite(v).all(),
         "nonfinite diagnostic")

    return {
        "median": float(np.median(v)),
        "mean": float(v.mean()),
        "p95": float(np.quantile(v, .95)),
        "max": float(v.max()),
    }


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--smoke", action="store_true"
    )

    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(SEED)

    if not args.smoke:
        need(torch.cuda.is_available(),
             "CUDA unavailable")

    device = torch.device(
        "cpu" if args.smoke else "cuda"
    )

    A, C, P, y, gids, X, original, parent, part = (
        L.load_atlas()
    )

    need(A.shape == (42, 2), "wrong TRAIN")
    need(P.shape == (42, 376), "wrong modes")
    need(X.shape == (4201, 2), "wrong physics")

    outdir = RUN / (
        "smoke" if args.smoke else "joint"
    )

    need(not outdir.exists(),
         "output already exists")

    def T(x):
        return J.T(x, device)

    models = []
    local = []
    source_hashes = {}

    for e, n in ((0, 21), (1, 27)):

        d = LOCAL / f"EXPERT_{e}"

        mp = d / "RUN_MANIFEST.json"

        m = json.loads(mp.read_text())

        need(
            m["status"]
            == "LOCAL_SPECIALIZATION_COMPLETE",
            "incomplete local campaign"
        )

        need(
            m["geometry_sha256"] == L.GEOMETRY_SHA
            and m["paired_release_sha256"] == J.DATA_SHA,
            "local provenance mismatch"
        )

        need(
            m["global_unique_paired_budget"] == 42
            and m["local_spectral_anchors"] == n
            and m["local_modal_anchors"] == n
            and m["spectral_only_anchors"] == 0,
            "invalid supervision budget"
        )

        need(
            m["validation_labels_used"] is False
            and m["reference_test_labels_used"] is False,
            "forbidden labels"
        )

        need(
            m["best"]["margin_pass"]
            and m["best"]["checkpoint"] == PARENT_FILES[e],
            "unexpected local parent"
        )

        cp = d / PARENT_FILES[e]

        need(
            sha(cp) == PARENT_SHA[e]
            == m["best"]["checkpoint_sha256"],
            "local parent digest mismatch"
        )

        mask = part[f"anchor_mask_{e}"]

        xm = part[f"physics_mask_{e}"]

        need(
            m["local_anchor_gids"] == gids[mask].tolist(),
            "local anchor ordering changed"
        )

        model = J.make_model(
            original, device
        )

        ck = torch.load(
            cp,
            map_location="cpu",
            weights_only=False
        )

        need(ck["expert"] == e,
             "wrong expert checkpoint")

        need(
            ck["geometry_sha256"] == L.GEOMETRY_SHA
            and ck["paired_release_sha256"] == J.DATA_SHA,
            "checkpoint provenance mismatch"
        )

        model.load_state_dict(
            ck["model"], strict=True
        )

        model.train()

        models.append(model)

        fp = d / "FIXED_PHYSICS.npz"

        need(
            sha(fp) == m["fixed_physics_sha256"],
            "fixed local physics changed"
        )

        with np.load(
            fp, allow_pickle=False
        ) as z:

            fixed_xy = z["xy"].copy()
            fixed_y = z["y"].copy()

        need(fixed_xy.shape == (512, 2),
             "invalid fixed local collocations")

        need(fixed_y.shape == (512,),
             "invalid fixed spatial collocations")

        for p in (cp, mp, fp):

            source_hashes[
                str(p.relative_to(ROOT))
            ] = sha(p)

        q = A[mask]
        c = C[mask]
        p = P[mask]

        ci = T(c.imag[:, None])

        local.append({
            "A": q,
            "C": c,
            "P": p,
            "gids": gids[mask],
            "X": X[xm],
            "fixed_xy": fixed_xy,
            "fixed_y": fixed_y,
            "ma": T(q[:, 0:1]),
            "aa": T(q[:, 1:2]),
            "cr": T(c.real[:, None]),
            "ci": ci,
            "pr": T(p.real),
            "pi": T(p.imag),
            "cnorm": T(
                np.abs(c[:, None])**2
            ).clamp_min(1e-30),
            "pnorm": T(
                np.sum(np.abs(p)**2, axis=1)
            ).clamp_min(1e-30),
            "margin": (0.5*ci).clamp(max=1e-3),
        })

    params = [
        p
        for model in models
        for p in model.parameters()
    ]

    need(
        sum(p.numel() for p in params) == 379848,
        "wrong total parameter count"
    )

    need(
        all(p.requires_grad for p in params),
        "unexpected frozen parameters"
    )

    Q = X[
        part["physics_mask_0"]
        & part["physics_mask_1"]
    ]

    need(Q.shape == (1989, 2),
         "wrong overlap geometry")

    # Same deterministic modal overlap audit as before.
    arng = np.random.default_rng(20261125)

    audit_indices = arng.choice(
        len(Q), size=64, replace=False
    )

    Qaudit = Q[audit_indices]

    # Do not reuse the 64 modal audit coordinates
    # for the modal consensus gradient.
    train_indices = np.setdiff1d(
        np.arange(len(Q)), audit_indices
    )

    global_file = J.RUN / (
        "W_A42_steps2000/FIXED_PHYSICS.npz"
    )

    source_hashes[
        str(global_file.relative_to(ROOT))
    ] = sha(global_file)

    with np.load(
        global_file, allow_pickle=False
    ) as z:

        global_xy = z["xy"].copy()
        global_y = z["y"].copy()

    def physics_values(model, xy, yy):

        with torch.enable_grad():

            terms = J.physics_terms(
                model, xy, yy, device
            )

            result = {
                k: float(terms[k].detach().item())
                for k in ("pde", "robin")
            }

        need(
            np.isfinite(list(result.values())).all(),
            "nonfinite physics diagnostic"
        )

        return result

    # Recompute B34 on exactly the same fixed points.

    b34 = J.make_model(original, device)
    b34.eval()

    b34_local = [
        physics_values(
            b34,
            d["fixed_xy"],
            d["fixed_y"]
        )
        for d in local
    ]

    b34_global = physics_values(
        b34, global_xy, global_y
    )

    del b34

    print(
        "C2_B34_LOCAL_PHYSICS",
        json.dumps(b34_local),
        flush=True
    )

    print(
        "C2_B34_GLOBAL_PHYSICS",
        json.dumps(b34_global),
        flush=True
    )

    outdir.mkdir(
        parents=True,
        exist_ok=False
    )

    json_new(
        outdir / "B34_PHYSICS_BASELINE.json",
        {
            "local": b34_local,
            "global": b34_global,
            "original_B34_sha256": J.PARENT_SHA,
        }
    )

    def eig(model, q):

        return model.eigenvalue(
            T(q[:, 0:1]),
            T(q[:, 1:2])
        )

    def predict_c(model, q):

        chunks = []

        with torch.no_grad():

            for i in range(0, len(q), 512):

                cr, ci = eig(
                    model, q[i:i+512]
                )

                chunks.append(
                    cr.cpu().numpy().reshape(-1)
                    + 1j*ci.cpu().numpy().reshape(-1)
                )

        return np.concatenate(chunks)

    def predict_p(model, q):

        chunks = []

        with torch.no_grad():

            for i in range(0, len(q), 8):

                z = q[i:i+8]

                pr, pi = J.predict_modes(
                    model,
                    T(z[:, 0:1]),
                    T(z[:, 1:2]),
                    y, device
                )

                chunks.append(
                    pr.cpu().numpy()
                    + 1j*pi.cpu().numpy()
                )

        return np.concatenate(chunks, axis=0)

    def anchor_quantities(e):

        model = models[e]
        d = local[e]

        cr, ci = model.eigenvalue(
            d["ma"], d["aa"]
        )

        pr, pi = J.predict_modes(
            model,
            d["ma"], d["aa"],
            y, device
        )

        ec2 = (
            (cr-d["cr"]).square()
            + (ci-d["ci"]).square()
        ) / d["cnorm"]

        ep2 = (
            (pr-d["pr"]).square()
            + (pi-d["pi"]).square()
        ).sum(dim=1) / d["pnorm"]

        return cr, ci, ec2, ep2

    def anchor_loss(e):

        _, ci, ec2, ep2 = anchor_quantities(e)

        qc = (
            ec2 / SPEC_TARGET**2
        ).reshape(-1)

        qp = (
            ep2 / MODE_TARGET**2
        ).reshape(-1)

        qpos = (
            torch.relu(local[e]["margin"]-ci)
            / POS_SCALE
        ).square().reshape(-1)

        v = torch.cat([
            torch.relu(qc-1.).square(),
            torch.relu(qp-1.).square(),
            qpos,
        ])

        return (
            TAU * (
                torch.logsumexp(v/TAU, dim=0)
                - math.log(v.numel())
            )
            + .10*v.mean()
            + .02*(qc.mean()+qp.mean())
        )

    def anchor_guard():

        with torch.no_grad():

            for e in (0, 1):

                cr, ci, ec2, ep2 = (
                    anchor_quantities(e)
                )

                if not all(
                    torch.isfinite(v).all().item()
                    for v in (cr, ci, ec2, ep2)
                ):
                    return False

                if not (
                    (ec2 < .02**2).all().item()
                    and (ep2 < .05**2).all().item()
                    and (ci > 0).all().item()
                ):
                    return False

        return True

    def local_positive_loss(e):

        _, ci = eig(
            models[e], local[e]["X"]
        )

        # Positive sign prior on the frozen
        # unstable-branch coordinate support.
        # No reference ci values are loaded here.

        v = (
            torch.relu(1e-6-ci)/1e-3
        ).square()

        return v.mean() + .10*v.max()

    def overlap_loss(qm, ym):

        cr0, ci0 = eig(models[0], Q)
        cr1, ci1 = eig(models[1], Q)

        n0 = (
            cr0.square()+ci0.square()
        ).clamp_min(1e-30).sqrt()

        n1 = (
            cr1.square()+ci1.square()
        ).clamp_min(1e-30).sqrt()

        scale = (
            .5*(n0+n1)
        ).clamp_min(1e-12)

        ec2 = (
            (cr0-cr1).square()
            + (ci0-ci1).square()
        ) / scale.square()

        spectral = ec2.mean() / .02**2

        pr0, pi0 = J.predict_modes(
            models[0],
            T(qm[:, 0:1]),
            T(qm[:, 1:2]),
            ym, device
        )

        pr1, pi1 = J.predict_modes(
            models[1],
            T(qm[:, 0:1]),
            T(qm[:, 1:2]),
            ym, device
        )

        pn0 = (
            pr0.square()+pi0.square()
        ).sum(dim=1).clamp_min(1e-30).sqrt()

        pn1 = (
            pr1.square()+pi1.square()
        ).sum(dim=1).clamp_min(1e-30).sqrt()

        pn = (
            .5*(pn0+pn1)
        ).clamp_min(1e-12)

        ep2 = (
            (pr0-pr1).square()
            + (pi0-pi1).square()
        ).sum(dim=1) / pn.square()

        modal = ep2.mean() / .05**2

        return spectral + modal

    def objective(samples, qm, ym, weights):

        wp, wpos, wo = weights

        sup = .5*sum(
            anchor_loss(e)
            for e in (0, 1)
        )

        phys = []

        for e in (0, 1):

            xy, yy = samples[e]

            terms = J.physics_terms(
                models[e], xy, yy, device
            )

            phys.append(sum(
                terms[k] / max(
                    b34_local[e][k], 1e-30
                )
                for k in ("pde", "robin")
            ))

        phy = .5*sum(phys)

        pos = .5*sum(
            local_positive_loss(e)
            for e in (0, 1)
        )

        ov = overlap_loss(qm, ym)

        total = (
            sup
            + wp*phy
            + wpos*pos
            + wo*ov
        )

        return total

    def routed_physics():

        owner = (
            global_xy[:, 1] > .1
        ).astype(int)

        result = {
            "pde": 0.0,
            "robin": 0.0,
        }

        for e in (0, 1):

            mask = owner == e

            if not mask.any():
                continue

            v = physics_values(
                models[e],
                global_xy[mask],
                global_y[mask]
            )

            for k in result:

                result[k] += (
                    mask.mean()*v[k]
                )

        return result

    def audit():

        record = {"local": []}

        for e in (0, 1):

            d = local[e]

            r, points = J.audit(
                models[e],
                d["A"], d["C"], d["P"],
                y, d["gids"], d["X"],
                d["fixed_xy"], d["fixed_y"],
                device
            )

            r.pop("old34_joint_positive", None)
            r.pop("new8_joint_positive", None)

            r["n_local"] = len(d["A"])

            r["physics_ratio_B34"] = {
                k: (
                    r["fixed_physics"][k]
                    / max(b34_local[e][k], 1e-30)
                )
                for k in ("pde", "robin")
            }

            record["local"].append(r)

        c0 = predict_c(models[0], Q)
        c1 = predict_c(models[1], Q)

        dc = (
            np.abs(c0-c1)
            / np.maximum(
                .5*(np.abs(c0)+np.abs(c1)),
                1e-30
            )
        )

        p0 = predict_p(models[0], Qaudit)
        p1 = predict_p(models[1], Qaudit)

        norm = np.maximum(
            .5*(
                np.linalg.norm(p0, axis=1)
                + np.linalg.norm(p1, axis=1)
            ),
            1e-30
        )

        dp_direct = (
            np.linalg.norm(p0-p1, axis=1)
            / norm
        )

        phase = np.angle(
            np.sum(np.conj(p0)*p1, axis=1)
        )

        aligned = p1*np.exp(
            -1j*phase[:, None]
        )

        dp = (
            np.linalg.norm(p0-aligned, axis=1)
            / norm
        )

        routed = np.empty(
            len(X), dtype=np.complex128
        )

        for e in (0, 1):

            mask = part["physics_owner"] == e

            routed[mask] = predict_c(
                models[e], X[mask]
            )

        need(
            np.isfinite(routed).all(),
            "nonfinite routed spectrum"
        )

        rg = routed_physics()

        cut = np.isclose(
            Q[:, 1], .1,
            rtol=0, atol=1e-12
        )

        need(int(cut.sum()) == 44,
             "interface geometry changed")

        record.update({
            "all_local_pass": all(
                r["train_joint_positive"]
                == r["n_local"]
                for r in record["local"]
            ),
            "overlap_spectral": describe(dc),
            "overlap_modal_direct": describe(dp_direct),
            "overlap_modal_aligned": describe(dp),
            "exact_cut_spectral": describe(dc[cut]),
            "overlap_sign_disagreement": int(
                ((c0.imag > 0) != (c1.imag > 0)).sum()
            ),
            "overlap_negative": [
                int((c0.imag < 0).sum()),
                int((c1.imag < 0).sum()),
            ],
            "routed_negative": int(
                (routed.imag < 0).sum()
            ),
            "routed_nonpositive": int(
                (routed.imag <= 0).sum()
            ),
            "routed_fixed_physics": rg,
            "routed_physics_ratio_B34": {
                k: (
                    rg[k]
                    / max(b34_global[k], 1e-30)
                )
                for k in ("pde", "robin")
            },
        })

        return record

    history = []

    def save_record(block, phase, accepted, scale):

        record = audit()

        need(record["all_local_pass"],
             "local supervision guard violated")

        record.update({
            "block": block,
            "phase": phase,
            "accepted": accepted,
            "backtracking_scale": scale,
        })

        if accepted:

            cp = outdir / (
                f"checkpoint_block{block:03d}.pt"
            )

            with cp.open("xb") as f:

                torch.save({
                    "models": {
                        "expert_0": models[0].state_dict(),
                        "expert_1": models[1].state_dict(),
                    },
                    "branch": "B",
                    "n_experts": 2,
                    "budget": 42,
                    "config": J.CFG,
                    "block": block,
                    "geometry_sha256": L.GEOMETRY_SHA,
                    "paired_release_sha256": J.DATA_SHA,
                    "parent_sha256": list(PARENT_SHA),
                    "original_B34_sha256": J.PARENT_SHA,
                    "spectral_anchors": 42,
                    "modal_anchors": 42,
                    "spectral_only_anchors": 0,
                    "status": "PHYSICS_PILOT_NOT_FROZEN",
                }, f)

            record["checkpoint"] = cp.name
            record["checkpoint_sha256"] = sha(cp)

        history.append(record)

        with (
            outdir / "HISTORY.jsonl"
        ).open("a") as f:

            f.write(
                json.dumps(
                    record, allow_nan=False
                ) + "\n"
            )

        print(
            "C2_PHYS_AUDIT",
            json.dumps(record, allow_nan=False),
            flush=True
        )

        return record

    need(anchor_guard(),
         "initial local anchor guard failed")

    initial = save_record(
        0, 0, True, 0.0
    )

    need(
        initial["routed_negative"] == 25
        and initial["overlap_sign_disagreement"] == 387
        and [
            r["train_joint_positive"]
            for r in initial["local"]
        ] == [21, 27],
        "local parent replay mismatch"
    )

    print("C2_PHYS_PARENT_REPLAY_PASS",
          flush=True)

    rng = np.random.default_rng(SEED)

    block = 0

    phases = (
        SCHEDULE[:1]
        if args.smoke
        else SCHEDULE
    )

    for phase, weights in enumerate(phases, 1):

        print(
            "C2_PHYS_PHASE",
            phase, "WEIGHTS", weights,
            flush=True
        )

        for _ in range(1 if args.smoke else 5):

            block += 1

            # New deterministic objective for each block.
            samples = [
                J.sample_physics(d["X"], rng)
                for d in local
            ]

            qm = Q[rng.choice(
                train_indices,
                size=32, replace=False
            )]

            ym = y[np.sort(rng.choice(
                len(y), size=64, replace=False
            ))]

            old = [
                p.detach().clone()
                for p in params
            ]

            optimizer = torch.optim.LBFGS(
                params,
                lr=1.,
                max_iter=2 if args.smoke else 20,
                max_eval=6 if args.smoke else 35,
                history_size=20,
                tolerance_grad=1e-10,
                tolerance_change=1e-13,
                line_search_fn="strong_wolfe"
            )

            def closure():

                optimizer.zero_grad(
                    set_to_none=True
                )

                loss = objective(
                    samples, qm, ym, weights
                )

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
                    "invalid gradients"
                )

                return loss

            # Identical collocations before/after
            # for the block-level loss comparison.
            old_loss = float(
                objective(
                    samples, qm, ym, weights
                ).detach().item()
            )

            optimizer.step(closure)

            proposed = [
                p.detach().clone()
                for p in params
            ]

            accepted = False
            accepted_scale = 0.

            for scale in (
                1., .5, .25, .125,
                .0625, .03125, .015625
            ):

                with torch.no_grad():

                    for p, a, b in zip(
                        params, old, proposed
                    ):

                        p.copy_(a+scale*(b-a))

                if not anchor_guard():
                    continue

                trial_loss = float(
                    objective(
                        samples, qm, ym, weights
                    ).detach().item()
                )

                if (
                    np.isfinite(trial_loss)
                    and trial_loss < old_loss
                ):

                    accepted = True
                    accepted_scale = scale
                    break

            if not accepted:

                with torch.no_grad():

                    for p, a in zip(params, old):
                        p.copy_(a)

            need(anchor_guard(),
                 "backtracking restoration failed")

            print(
                "C2_PHYS_BLOCK",
                block,
                "PHASE", phase,
                "ACCEPTED", accepted,
                "SCALE", accepted_scale,
                flush=True
            )

            save_record(
                block, phase,
                accepted, accepted_scale
            )

            del optimizer, old, proposed

    json_new(
        outdir / "RUN_MANIFEST.json",
        {
            "status": (
                "SMOKE_COMPLETE"
                if args.smoke
                else "PHYSICS_PILOT_COMPLETE"
            ),
            "trainer_sha256": sha(__file__),
            "local_trainer_sha256": sha(SOURCE),
            "geometry_sha256": L.GEOMETRY_SHA,
            "paired_release_sha256": J.DATA_SHA,
            "original_B34_sha256": J.PARENT_SHA,
            "source_sha256": source_hashes,
            "supervision": {
                "unique_coordinates": 42,
                "spectral": 42,
                "modal": 42,
                "spectral_only": 0,
            },
            "schedule": SCHEDULE,
            "validation_labels_used": False,
            "reference_test_labels_used": False,
            "history": history,
            "final": history[-1],
        }
    )

    print(
        "C2_PHYS_SMOKE_PASS"
        if args.smoke
        else "C2_PHYS_PILOT_COMPLETE",
        flush=True
    )


if __name__ == "__main__":
    main()

