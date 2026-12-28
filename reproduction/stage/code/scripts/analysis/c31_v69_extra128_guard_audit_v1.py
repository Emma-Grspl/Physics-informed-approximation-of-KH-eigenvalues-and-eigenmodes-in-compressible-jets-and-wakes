#!/usr/bin/env python3

"""V69: deterministic B38 replay and TRAIN-only diagnostic audit."""

import argparse
import copy
import csv
import hashlib
import inspect
import json
import math
import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


ROOT = Path.cwd()

SOURCE = ROOT / (
    "code/scripts/analysis/"
    "c31_b38_guarded_spectral_pilot_fix1.py"
)

OLD = ROOT / (
    "results/analysis/"
    "C31_B38_GUARDED_SPECTRAL_PILOT_V1"
)

OUT = ROOT / (
    "results/analysis/"
    "C31_V69_EXTRA128_GUARD_AUDIT_V1"
)

PROTOCOL = "C31_V69_EXTRA128_GUARD_AUDIT_V1"

PROBES = tuple(2.0 ** (-k) for k in range(6, 13)) + (0.0,)

THRESHOLD = 0.02


def need(ok, msg):
    if not ok:
        raise RuntimeError("V69_STOP: " + msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def same(a, b):
    """Numerical comparison of historical diagnostic manifests."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            same(a[k], b[k]) for k in a
        )

    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(
            same(x, y) for x, y in zip(a, b)
        )

    if isinstance(a, float) or isinstance(b, float):
        return (
            isinstance(a, (float, int))
            and isinstance(b, (float, int))
            and math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-12)
        )

    return a == b


def exact_state(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a, b)

    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(
            exact_state(a[k], b[k]) for k in a
        )

    if isinstance(a, (list, tuple)):
        return (
            isinstance(b, (list, tuple))
            and len(a) == len(b)
            and all(exact_state(x, y) for x, y in zip(a, b))
        )

    return a == b


def write_json(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def write_csv(path, rows):
    need(bool(rows), "empty CSV: " + str(path))

    with Path(path).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalize_key(key):
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def reference_columns(rows, spectral):
    """
    Discover the actual real/imaginary reference columns.

    Ambiguous or unsupported schemas cause a stop.
    Pointwise masks are independently verified against
    the historical b36.spectral helper.
    """
    keys = list(rows[0].keys())
    pairs = []

    for kr in keys:
        nr = normalize_key(kr)

        for old, new in (
            ("cr", "ci"),
            ("creal", "cimag"),
            ("cre", "cim"),
            ("realc", "imagc"),
        ):
            if old not in nr:
                continue

            ni = nr.replace(old, new, 1)

            for ki in keys:
                if normalize_key(ki) != ni:
                    continue

                pair = (kr, ki)

                if pair not in pairs:
                    pairs.append(pair)

    valid = []

    for kr, ki in pairs:
        try:
            ref = np.asarray([
                [float(r[kr]), float(r[ki])]
                for r in rows
            ], dtype=np.float64)

            if (
                ref.shape == (128, 2)
                and np.isfinite(ref).all()
                and np.all(np.linalg.norm(ref, axis=1) > 0)
            ):
                valid.append((kr, ki, ref))
        except (KeyError, ValueError, TypeError):
            continue

    need(
        bool(valid),
        "reference columns not identified; row keys=" + repr(keys)
    )

    src = inspect.getsource(spectral)

    explicit = [
        item for item in valid
        if all(
            repr(k) in src or json.dumps(k) in src
            for k in item[:2]
        )
    ]

    if explicit:
        valid = explicit

    first = valid[0]

    need(
        all(np.array_equal(first[2], v[2]) for v in valid),
        "ambiguous reference columns: "
        + repr([v[:2] for v in valid])
    )

    return first


@contextmanager
def diagnostic_context(model, device):
    """
    Isolate diagnostic calls from the replay RNG and
    restore every module's original training flag.
    """
    flags = [(m, m.training) for m in model.modules()]
    np_state = np.random.get_state()

    devices = (
        [torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )

    with torch.random.fork_rng(devices=devices):
        try:
            model.eval()
            yield
        finally:
            for module, flag in flags:
                module.training = flag

            np.random.set_state(np_state)


def dot(a, b):
    return sum(
        float((x.detach() * y.detach()).sum().item())
        for x, y in zip(a, b)
        if x is not None and y is not None
    )


def norm(a):
    return math.sqrt(max(0.0, dot(a, a)))


def cosine(a, b):
    den = norm(a) * norm(b)
    return dot(a, b) / den if den > 0 else None


def optimizer_stats(opt, params):
    first = []
    second = []
    steps = []

    for p in params:
        state = opt.state.get(p, {})

        if "exp_avg" in state:
            first.append(state["exp_avg"])

        if "exp_avg_sq" in state:
            second.append(state["exp_avg_sq"])

        if "step" in state:
            steps.append(int(state["step"]))

    return {
        "adam_step_min": min(steps) if steps else 0,
        "adam_step_max": max(steps) if steps else 0,
        "first_moment_l2": norm(first),
        "second_moment_l2": norm(second),
    }


def metrics(errors):
    return {
        "mean_error": float(np.mean(errors)),
        "median_error": float(np.median(errors)),
        "p95_error": float(np.quantile(errors, .95)),
        "max_error": float(np.max(errors)),
        "relative_mse": float(np.mean(errors ** 2)),
        "excess_mse": float(
            np.mean(np.maximum(errors - THRESHOLD, 0) ** 2)
        ),
    }


class Audit:

    def __init__(
        self, method, model, b36, extra, device,
        eigenvalues, alpha_bins, base, dev0
    ):
        self.method = method
        self.b36 = b36
        self.extra = extra
        self.device = device
        self.eigenvalues = eigenvalues

        self.old_manifest = OLD / method / "RUN_MANIFEST.json"
        self.historical = json.loads(self.old_manifest.read_text())

        need(
            len(self.historical["history"]) == 5,
            "historical manifest incomplete"
        )

        self.kr, self.ki, self.ref = reference_columns(
            extra, b36.spectral
        )

        self.xy = np.asarray([
            [float(r["Mach"]), float(r["alpha"])]
            for r in extra
        ], dtype=np.float64)

        self.ref_norm = np.linalg.norm(self.ref, axis=1)
        self.alpha_bins = alpha_bins(extra)
        self.mach_bins = np.searchsorted(
            [.9, 1.0, 1.3, 1.45, 1.5],
            self.xy[:, 0],
            side="right"
        )

        self.pred0, self.err0, self.ok0 = self.measure(model)

        need(int(self.ok0.sum()) == 110, "baseline extra128 != 110")

        initial = {
            "step": 1,
            "decision": "CERTIFIED_REPLAY",
            "train_gate": base,
            "dev_only": dev0,
        }

        need(
            same(initial, self.historical["history"][0]),
            "initial B38 manifest mismatch"
        )

        self.baseline_rows = []
        self.points = []
        self.proposals = []
        self.crossings = []
        self.regional = []
        self.gradients = []
        self.optimizers = []
        self.rollbacks = []

        for j in range(128):
            self.baseline_rows.append({
                "point_id": j,
                "Mach": float(self.xy[j, 0]),
                "alpha": float(self.xy[j, 1]),
                "alpha_bin": int(self.alpha_bins[j]),
                "mach_bin": int(self.mach_bins[j]),
                "cr_ref": float(self.ref[j, 0]),
                "ci_ref": float(self.ref[j, 1]),
                "cr_initial": float(self.pred0[j, 0]),
                "ci_initial": float(self.pred0[j, 1]),
                "error_initial": float(self.err0[j]),
                "margin_to_2pct": float(THRESHOLD - self.err0[j]),
                "pass_initial": int(self.ok0[j]),
            })

        print(
            "V69_BASELINE", method,
            "REFERENCE_COLUMNS", self.kr, self.ki,
            "PASS", int(self.ok0.sum()),
            "METRICS", metrics(self.err0),
            flush=True
        )

    def measure(self, model):
        with diagnostic_context(model, self.device):

            pred = self.eigenvalues(
                model, self.xy, self.device
            ).detach().cpu().numpy()

            summary, mask, negative = self.b36.spectral(
                model, self.extra, self.device
            )

        mask = np.asarray(mask, dtype=bool).reshape(-1)

        err = np.linalg.norm(
            pred - self.ref, axis=1
        ) / self.ref_norm

        need(np.isfinite(err).all(), "nonfinite relative error")

        ok = err < THRESHOLD

        need(
            np.array_equal(ok, mask),
            "pointwise mask differs from b36.spectral"
        )

        need(
            int(ok.sum()) == int(summary["spectral_pass"]),
            "spectral count mismatch"
        )

        return pred, err, ok

    def before(self, step, model, params, opt):
        self.clipped = [
            p.grad.detach().clone() if p.grad is not None else None
            for p in params
        ]

        self.opt_before = optimizer_stats(opt, params)

        with diagnostic_context(model, self.device):
            with torch.enable_grad():

                pred = self.eigenvalues(
                    model, self.xy, self.device, with_grad=True
                )

                ref = torch.as_tensor(
                    self.ref,
                    device=self.device,
                    dtype=torch.float64
                )

                den = torch.as_tensor(
                    self.ref_norm,
                    device=self.device,
                    dtype=torch.float64
                )

                errors = torch.linalg.vector_norm(
                    pred - ref, dim=1
                ) / den

                objectives = {
                    "relative_mse": errors.square().mean(),
                    "excess_mse": torch.relu(
                        errors - THRESHOLD
                    ).square().mean(),
                }

                ids = [
                    i for i, p in enumerate(params)
                    if p.requires_grad
                ]

                trainable = [params[i] for i in ids]

                self.extra_gradients = {}

                for k, loss in objectives.items():

                    grads = torch.autograd.grad(
                        loss,
                        trainable,
                        retain_graph=(k == "relative_mse"),
                        allow_unused=True
                    )

                    aligned = [None] * len(params)

                    for i, g in zip(ids, grads):
                        if g is not None:
                            aligned[i] = g.detach().clone()

                    self.extra_gradients[k] = (
                        float(loss.detach().item()),
                        aligned
                    )

        need(
            all(
                (p.grad is None and g is None)
                or (
                    p.grad is not None
                    and g is not None
                    and torch.equal(p.grad, g)
                )
                for p, g in zip(params, self.clipped)
            ),
            "diagnostic gradient modified historical .grad"
        )

    def after(self, step, params, old_params, proposed, opt):
        delta = [
            y - x for x, y in zip(old_params, proposed)
        ]

        update_norm = norm(delta)

        self.optimizers.append({
            "step": step,
            "update_l2": update_norm,
            "update_max": max(
                float(d.abs().max().item()) for d in delta
            ),
            "clipped_gradient_l2": norm(self.clipped),
            "clipped_gradient_dot_update": dot(
                self.clipped, delta
            ),
            "clipped_gradient_cosine_update": cosine(
                self.clipped, delta
            ),
            **{
                "before_" + k: v
                for k, v in self.opt_before.items()
            },
            **{
                "after_" + k: v
                for k, v in optimizer_stats(opt, params).items()
            },
        })

        for objective, (value, g) in self.extra_gradients.items():

            slope = dot(g, delta)

            self.gradients.append({
                "step": step,
                "objective": objective,
                "initial_loss": value,
                "gradient_l2": norm(g),
                "adam_update_l2": update_norm,
                "directional_derivative": slope,
                "cosine_gradient_update": cosine(g, delta),
                "cosine_gradient_pcgrad": cosine(
                    g, self.clipped
                ),
            })

            print(
                "V69_DIRECTION", self.method,
                step, objective,
                "G_DOT_DELTA", slope,
                "COS", cosine(g, delta),
                flush=True
            )

        self.extra_gradients = {}
        self.clipped = []

    def candidate(
        self, step, fraction, candidate, checks, model, phase
    ):
        pred, err, ok = self.measure(model)

        need(
            int(ok.sum()) == candidate["extra128_pass"],
            "candidate spectral count mismatch"
        )

        need(
            [
                int(ok[self.alpha_bins == i].sum())
                for i in range(5)
            ] == candidate["extra128_by_alpha"],
            "candidate alpha-bin mismatch"
        )

        lost = self.ok0 & ~ok
        gained = ~self.ok0 & ok
        de = err - self.err0

        if fraction == 0:
            need(
                np.max(np.abs(pred - self.pred0)) <= 1e-12
                and np.array_equal(ok, self.ok0)
                and all(checks.values()),
                "zero displacement control failed"
            )

        row = {
            "step": step,
            "phase": phase,
            "fraction": fraction,
            "all_guards_pass": int(all(checks.values())),
            "failed_guards": ";".join(
                k for k, v in checks.items() if not v
            ),
            "extra128_pass": int(ok.sum()),
            "lost_pass": int(lost.sum()),
            "gained_pass": int(gained.sum()),
            "net_pass": int(ok.sum() - self.ok0.sum()),
            "improved_points": int((de < 0).sum()),
            "worsened_points": int((de > 0).sum()),
            "mean_delta_error": float(de.mean()),
            "max_delta_error": float(de.max()),
            "min_delta_error": float(de.min()),
            "train34_pass": candidate["train34_pass"],
            "modal34_pass": candidate["modal_train34_pass"],
            "pde_mse": candidate["pde_mse"],
            "robin_mse": candidate["robin_mse"],
            "teacher_p95": candidate["teacher_change_p95"],
            **metrics(err),
        }

        self.proposals.append(row)

        for j in range(128):

            point = {
                **self.baseline_rows[j],
                "step": step,
                "phase": phase,
                "fraction": fraction,
                "cr_candidate": float(pred[j, 0]),
                "ci_candidate": float(pred[j, 1]),
                "delta_cr": float(
                    pred[j, 0] - self.pred0[j, 0]
                ),
                "delta_ci": float(
                    pred[j, 1] - self.pred0[j, 1]
                ),
                "error_candidate": float(err[j]),
                "delta_error": float(de[j]),
                "pass_candidate": int(ok[j]),
                "transition": (
                    "PASS_TO_FAIL" if lost[j]
                    else "FAIL_TO_PASS" if gained[j]
                    else "UNCHANGED"
                ),
            }

            self.points.append(point)

            if lost[j] or gained[j]:
                self.crossings.append(point)

        for axis, bins in (
            ("alpha", self.alpha_bins),
            ("Mach", self.mach_bins),
        ):
            for k in np.unique(bins):

                select = bins == k

                self.regional.append({
                    "step": step,
                    "phase": phase,
                    "fraction": fraction,
                    "axis": axis,
                    "bin": int(k),
                    "n": int(select.sum()),
                    "initial_pass": int(self.ok0[select].sum()),
                    "candidate_pass": int(ok[select].sum()),
                    "lost_pass": int(lost[select].sum()),
                    "gained_pass": int(gained[select].sum()),
                    "initial_mean_error": float(
                        self.err0[select].mean()
                    ),
                    "mean_delta_error": float(
                        de[select].mean()
                    ),
                    **metrics(err[select]),
                })

        print(
            "V69_PROPOSAL", self.method,
            "STEP", step, "PHASE", phase,
            "FRACTION", fraction,
            "PASS", row["extra128_pass"],
            "LOST", row["lost_pass"],
            "GAINED", row["gained_pass"],
            "MEAN_DELTA", row["mean_delta_error"],
            "GUARDS", row["all_guards_pass"],
            flush=True
        )

    def verify_step(
        self, obj, params, old_params, opt, old_optimizer
    ):
        step = obj["step"]
        expected = self.historical["history"][step - 1]

        need(
            same(obj, expected),
            "historical B38 replay mismatch at step " + str(step)
        )

        need(
            obj["decision"] == "REJECT_ROLLBACK",
            "unexpected historical acceptance"
        )

        parameters_restored = all(
            torch.equal(p.detach(), x)
            for p, x in zip(params, old_params)
        )

        optimizer_restored = exact_state(
            opt.state_dict(), old_optimizer
        )

        need(parameters_restored, "parameter rollback mismatch")
        need(optimizer_restored, "Adam rollback mismatch")

        self.rollbacks.append({
            "step": step,
            "historical_manifest_match": True,
            "parameters_restored": parameters_restored,
            "optimizer_restored": optimizer_restored,
        })

        print(
            "V69_REPLAY_PASS", self.method, step,
            "PARAMETERS_AND_ADAM_RESTORED",
            flush=True
        )

    def write(self, target):

        need(len(self.rollbacks) == 4, "incomplete rollback audit")
        need(len(self.proposals) == 56, "incomplete proposal audit")
        need(len(self.points) == 56 * 128, "incomplete pointwise audit")

        tables = {
            "BASELINE_EXTRA128.csv": self.baseline_rows,
            "STEP_PROPOSALS.csv": self.proposals,
            "EXTRA128_POINTWISE.csv": self.points,
            "THRESHOLD_CROSSINGS.csv": self.crossings,
            "REGIONAL_METRICS.csv": self.regional,
            "GRADIENT_DIAGNOSTICS.csv": self.gradients,
            "OPTIMIZER_DIAGNOSTICS.csv": self.optimizers,
            "GUARD_DECISIONS.csv": [
                {
                    "step": r["step"],
                    "phase": r["phase"],
                    "fraction": r["fraction"],
                    "all_guards_pass": r["all_guards_pass"],
                    "failed_guards": r["failed_guards"],
                }
                for r in self.proposals
            ],
        }

        for name, rows in tables.items():
            write_csv(target / name, rows)

        lost_counts = {}

        for r in self.crossings:
            if r["transition"] == "PASS_TO_FAIL":
                j = str(r["point_id"])
                lost_counts[j] = lost_counts.get(j, 0) + 1

        admissible = {
            str(step): [
                r["fraction"]
                for r in self.proposals
                if r["step"] == step
                and r["fraction"] > 0
                and r["all_guards_pass"]
            ]
            for step in range(2, 6)
        }

        summary = {
            "protocol": PROTOCOL,
            "status": "COMPLETE_DIAGNOSTIC_ONLY",
            "method": self.method,
            "historical_replay_verified": True,
            "original_source_sha256": sha(SOURCE),
            "audit_source_sha256": sha(Path(__file__)),
            "historical_manifest_sha256": sha(self.old_manifest),
            "reference_columns": [self.kr, self.ki],
            "baseline_pass": int(self.ok0.sum()),
            "baseline_metrics": metrics(self.err0),
            "n_proposals": len(self.proposals),
            "n_pointwise_rows": len(self.points),
            "extended_fractions": list(PROBES),
            "alpha_bin_edges": [.005, .01, .05, .15],
            "mach_bin_edges": [.9, 1.0, 1.3, 1.45, 1.5],
            "admissible_nonzero_fractions": admissible,
            "lost_point_frequency": lost_counts,
            "rollbacks": self.rollbacks,
            "new_training_updates_accepted": 0,
            "new_model_checkpoint_created": False,
            "audit_file_sha256": {
                name: sha(target / name)
                for name in tables
            },
            "replay_manifest_sha256": sha(
                target / "RUN_MANIFEST.json"
            ),
        }

        write_json(target / "AUDIT_SUMMARY.json", summary)

        print(
            "V69_COMPLETE", self.method,
            "PROPOSALS", len(self.proposals),
            "POINTWISE_ROWS", len(self.points),
            "ADMISSIBLE", admissible,
            flush=True
        )


def patched_source():
    """
    Instrument exact B38 hooks.

    No historical source file is modified.
    Every hook must match exactly once.
    """
    text = SOURCE.read_text()

    def after(old, new):
        nonlocal text
        need(
            text.count(old) == 1,
            "source hook mismatch: " + old
        )
        text = text.replace(old, old + "\n" + new, 1)

    after(
        "    history=[{'step':1,'decision':'CERTIFIED_REPLAY',"
        "'train_gate':base,'dev_only':dev0}]",
        "    audit=Audit(method,model,b36,extra,device,"
        "eigenvalues,alpha_bins,base,dev0)"
    )

    after(
        "        old_optimizer=copy.deepcopy(opt.state_dict())",
        "        audit.before(step,model,params,opt)"
    )

    after(
        "        proposed=[p.detach().clone() for p in params]",
        "        audit.after(step,params,old_params,proposed,opt)"
    )

    after(
        "            checks=gate_checks(candidate,base,"
        "method=='protected')",
        "            audit.candidate(step,frac,candidate,"
        "checks,model,'historical')"
    )

    hook = "        if accepted is None:"

    need(text.count(hook) == 1, "probe hook mismatch")

    probe_code = """
        need(accepted is None,'historical proposal unexpectedly accepted')

        # Additional probes are NEVER used for acceptance.
        for audit_frac in PROBES:
            with torch.no_grad():
                for p,x,y0 in zip(params,old_params,proposed):
                    p.copy_(x+audit_frac*(y0-x))

            audit_candidate=training_gate(
                model,b36,mod,anchors,extra,yr,pr,
                fixed_xy,fixed_y,teacher_coords,teacher_c,device
            )

            audit_checks=gate_checks(
                audit_candidate,base,method=='protected'
            )

            audit.candidate(
                step,audit_frac,audit_candidate,
                audit_checks,model,'extended_probe'
            )
"""

    text = text.replace(hook, probe_code + "\n" + hook, 1)

    after(
        "        history.append(obj)",
        "        audit.verify_step(obj,params,old_params,"
        "opt,old_optimizer)"
    )

    after(
        "    with (target/'RUN_MANIFEST.json').open("
        "'x',encoding='utf-8') as f:f.write(safe_json(manifest))",
        "    audit.write(target)"
    )

    return text


def load_instrumented():
    need(ROOT.name == "Part_III", "wrong working directory")
    need(SOURCE.is_file(), "B38 source missing")

    text = patched_source()

    namespace = {
        "__name__": "c31_v69_instrumented_b38",
        "__file__": str(SOURCE),
        "Audit": Audit,
        "PROBES": PROBES,
    }

    exec(
        compile(text, str(SOURCE), "exec"),
        namespace
    )

    namespace["OUT"] = OUT

    return namespace


def preflight():
    ns = load_instrumented()

    ns["selftest"]()
    ns["preflight"]()

    for method in ("guard", "protected"):
        old = OLD / method / "RUN_MANIFEST.json"
        need(old.is_file(), "missing historical manifest")

        m = json.loads(old.read_text())

        need(
            all(
                x["decision"] == "REJECT_ROLLBACK"
                for x in m["history"][1:]
            ),
            "historical acceptance unexpectedly present"
        )

        need(
            not (OUT / method).exists(),
            "V69 output already exists: " + method
        )

    _, _, b36, _, fixture = ns["load"]()
    extra = fixture[2]

    kr, ki, ref = reference_columns(extra, b36.spectral)

    print("V69_SPECTRAL_HELPER")
    print(inspect.getsource(b36.spectral))

    print(
        "V69_PREFLIGHT_PASS",
        "SOURCE_SHA", sha(SOURCE),
        "REFERENCE_COLUMNS", kr, ki,
        "REF_SHAPE", ref.shape,
        "PROBES", PROBES,
        flush=True
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action", choices=("preflight", "pilot")
    )

    parser.add_argument(
        "--method",
        choices=("guard", "protected"),
        default="guard"
    )

    args = parser.parse_args()

    if args.action == "preflight":
        preflight()
    else:
        ns = load_instrumented()
        ns["run"](args.method)


if __name__ == "__main__":
    main()
