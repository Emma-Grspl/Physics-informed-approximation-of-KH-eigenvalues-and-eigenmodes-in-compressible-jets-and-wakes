#!/usr/bin/env python3

"""B40: active-set spectral pilot continuing frozen B39."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path.cwd()

B39_PATH = ROOT / (
    "code/scripts/analysis/"
    "c31_b39_multi_direction_spectral_pilot_v1.py"
)

PARENT = ROOT / (
    "results/analysis/"
    "C31_B39_MULTI_DIRECTION_SPECTRAL_PILOT_V1/pilot"
)

PARENT_SHA = (
    "23917044c88db6c4eee914f2d596771c"
    "75680dce4b77bf3360125ead1fd323dd"
)

PROTOCOL = "C31_B40_ACTIVE_SET_SPECTRAL_PILOT_V1"

OUT = ROOT / "results/analysis" / PROTOCOL

ACTIVE_THRESHOLD = .0195
CRITICAL_THRESHOLD = .0199
MAX_ACTIVE = 4
PASS_THRESHOLD = .02


def need(ok, msg):
    if not ok:
        raise RuntimeError("B40_STOP: " + msg)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)

    return h.hexdigest()


def verify_parent():

    manifest = json.loads(
        (PARENT / "RUN_MANIFEST.json").read_text()
    )

    need(
        manifest["status"]
        == "COMPLETE_DEVELOPMENT_PILOT",
        "B39 incomplete"
    )

    need(
        manifest["accepted_steps"] == 2,
        "unexpected B39 accepted steps"
    )

    need(
        manifest["source_sha256"]["b39"]
        == sha(B39_PATH),
        "B39 source changed"
    )

    for name, expected in manifest[
        "artifact_sha256"
    ].items():

        need(
            sha(PARENT / name) == expected,
            "B39 artifact mismatch: " + name
        )

    checkpoint = (
        PARENT / "checkpoint_final_train_only.pt"
    )

    need(
        sha(checkpoint) == PARENT_SHA,
        "B39 checkpoint SHA mismatch"
    )

    need(
        manifest["checkpoint"]["sha256"]
        == PARENT_SHA,
        "B39 manifest checkpoint SHA mismatch"
    )

    final = manifest["final"]["dev_only"]

    need(
        (
            final["c11_spectral"],
            final["c11_modal"],
            final["c11_joint_positive"],
            final["c11_negative_ci"]
        ) == (890, 229, 161, 0),
        "unexpected B39 development baseline"
    )

    return checkpoint, manifest


def active_ids(errors):

    errors = np.asarray(errors, dtype=np.float64)

    ids = np.flatnonzero(
        (errors >= ACTIVE_THRESHOLD)
        & (errors < PASS_THRESHOLD)
    )

    ids = sorted(
        ids.tolist(),
        key=lambda j: (-errors[j], j)
    )

    return ids[:MAX_ACTIVE]


def patch_source():

    text = B39_PATH.read_text()

    def replace(old, new):
        nonlocal text

        need(
            text.count(old) == 1,
            "source hook mismatch: " + repr(old[:120])
        )

        text = text.replace(old, new, 1)

    def after(old, new):
        replace(old, old + "\n" + new)

    # Isolate the experiment and extend backtracking.
    replace(
        'PROTOCOL = "C31_B39_MULTI_DIRECTION_SPECTRAL_PILOT_V1"',
        'PROTOCOL = "C31_B40_ACTIVE_SET_SPECTRAL_PILOT_V1"'
    )

    replace(
        "FRACTIONS = tuple(2.0 ** (-k) for k in range(7))",
        "FRACTIONS = tuple(2.0 ** (-k) for k in range(9))"
    )

    # B39 setup first reproduces B37.
    # Only after its certified replay do we load B39.
    after(
        "    current_gate = base_gate",
        """
    parent_ck, parent_manifest = verify_parent()

    parent_state = torch.load(
        parent_ck,
        map_location="cpu",
        weights_only=False
    )["model"]

    model.load_state_dict(parent_state, strict=True)
    model.eval()

    del parent_state

    current, pred0, err0, ok0 = spectral()
    current_gate = gate()

    dev0 = B38.dev_summary(
        model, b36, mod, fixture,
        fixed_xy, fixed_y, device
    )

    need(
        V69.same(
            current, parent_manifest["final"]["train"]
        ),
        "B39 continuous baseline mismatch"
    )

    need(
        V69.same(
            current_gate,
            parent_manifest["final"]["train_gate"]
        ),
        "B39 training gate mismatch"
    )

    need(
        V69.same(
            dev0, parent_manifest["final"]["dev_only"]
        ),
        "B39 development baseline mismatch"
    )

    print(
        "B40_PARENT_REPLAY_PASS",
        "CHECKPOINT", PARENT_SHA,
        "POINT98_ERROR", format(err0[98], ".17g"),
        "POINT98_MARGIN", format(.02-err0[98], ".17g"),
        "ACTIVE_IDS", active_ids(err0),
        flush=True
    )
"""
    )

    # Extend the original spectral objective dictionary
    # before computing its gradients.
    replace(
        "            grads = {}",
        """
            active = active_ids(
                err.detach().cpu().numpy()
            )

            for j in active:
                objectives["point_" + str(j)] = err[j].square()

            grads = {}
"""
    )

    # Original individual directions are automatically
    # generated from the expanded gradient dictionary.
    after(
        '        directions["common_joint"] = common_joint',
        """
        active_set = {
            k: g for k, g in grads.items()
            if k.startswith("point_")
        }

        active_weights = {}

        if active_set:

            da, wa = direction_common({
                **spectral_set,
                **active_set,
            })

            dj, wja = direction_common({
                **spectral_set,
                **active_set,
                "pcgrad": g_pc,
            })

            directions["common_active_spectral"] = da
            directions["common_active_joint"] = dj

            active_weights = {
                "common_active_spectral": wa,
                "common_active_joint": wja,
            }
"""
    )

    replace(
        'else wj if name == "common_joint"\n                    else {}',
        'else wj if name == "common_joint"\n'
        '                    else active_weights.get(name, {})'
    )

    # Measure the exact current TRAIN state.
    after(
        "        old_state = snapshot(model)",
        """
        now, _, current_err, current_ok = spectral()

        need(
            V69.same(now, current),
            "current spectral state mismatch"
        )

        active = active_ids(current_err)

        critical = (
            (current_err >= CRITICAL_THRESHOLD)
            & current_ok
        )

        critical_ids = np.flatnonzero(critical).tolist()

        print(
            "B40_ACTIVE_SET", step,
            "ACTIVE", active,
            "CRITICAL", critical_ids,
            "POINT98_ERROR",
            format(current_err[98], ".17g"),
            "POINT98_MARGIN",
            format(.02-current_err[98], ".17g"),
            flush=True
        )
"""
    )

    replace(
        "                candidate, _, _, _ = spectral()",
        "                candidate, _, candidate_err, candidate_ok = spectral()"
    )

    # New individual guard, applied only to critical
    # references already passing the scientific threshold.
    after(
        "                candidate_gate = None",
        """
                checks["critical_points_not_worse"] = bool(
                    np.all(
                        candidate_err[critical]
                        <= current_err[critical] + TOL
                    )
                )

                lost_ids = np.flatnonzero(
                    current_ok & ~candidate_ok
                ).tolist()

                gained_ids = np.flatnonzero(
                    ~current_ok & candidate_ok
                ).tolist()
"""
    )

    # Audit every proposed displacement, including those
    # rejected before the physical/modal checks.
    replace(
        "                trials.append(row)",
        """
                row.update({
                    "active_ids": json.dumps(active),
                    "critical_ids": json.dumps(critical_ids),
                    "lost_pass_ids": json.dumps(lost_ids),
                    "gained_pass_ids": json.dumps(gained_ids),
                    "lost_pass_count": len(lost_ids),
                    "gained_pass_count": len(gained_ids),
                    "point98_error_before": float(current_err[98]),
                    "point98_error_candidate": float(candidate_err[98]),
                    "point98_margin_candidate": float(
                        .02-candidate_err[98]
                    ),
                    "critical_max_before": (
                        float(current_err[critical].max())
                        if critical.any() else None
                    ),
                    "critical_max_candidate": (
                        float(candidate_err[critical].max())
                        if critical.any() else None
                    ),
                })

                trials.append(row)
"""
    )

    # Selection remains entirely TRAIN-only.
    #
    # Preserve total PASS as the first criterion.
    # If critical points exist, preferentially restore
    # their safety margin among fully admissible proposals.
    replace(
        "                key = selection_key(candidate)",
        """
                old_key = selection_key(candidate)

                key = (
                    old_key[0],
                    (
                        float(candidate_err[critical].max())
                        if critical.any() else 0.
                    ),
                    *old_key[1:]
                )
"""
    )

    # Explicit provenance for the B40 checkpoint.
    replace(
        '"starting_checkpoint_sha256":\n'
        '                B38.V3_PC_SHA,',
        '"starting_checkpoint_sha256": PARENT_SHA,\n'
        '            "historical_b37_sha256": B38.V3_PC_SHA,'
    )

    replace(
        '"b39": B38.sha(Path(__file__)),',
        '"b39": B38.sha(B39_PATH),\n'
        '            "b40": B38.sha(Path(__file__)),'
    )

    after(
        '        "status": "COMPLETE_DEVELOPMENT_PILOT",',
        """
        "parent_checkpoint_sha256": PARENT_SHA,
        "active_threshold": ACTIVE_THRESHOLD,
        "critical_threshold": CRITICAL_THRESHOLD,
        "maximum_active_gradients": MAX_ACTIVE,
"""
    )

    # Give the inherited diagnostic log messages
    # their new protocol prefix.
    text = text.replace('"B39_', '"B40_')

    return text


def main():

    need(ROOT.name == "Part_III", "wrong repository")

    checkpoint, manifest = verify_parent()

    print(
        "B40_PARENT_INTEGRITY_PASS",
        str(checkpoint),
        PARENT_SHA,
        flush=True
    )

    # Compile the instrumented source without touching
    # the original B39 file.
    text = patch_source()

    namespace = {
        "__name__": "c31_b40_instrumented_b39",
        "__file__": str(Path(__file__).resolve()),
        "verify_parent": verify_parent,
        "active_ids": active_ids,
        "PARENT_SHA": PARENT_SHA,
        "B39_PATH": B39_PATH,
        "ACTIVE_THRESHOLD": ACTIVE_THRESHOLD,
        "CRITICAL_THRESHOLD": CRITICAL_THRESHOLD,
        "MAX_ACTIVE": MAX_ACTIVE,
    }

    exec(
        compile(
            text,
            str(B39_PATH) + "::B40",
            "exec"
        ),
        namespace
    )

    need(
        namespace["OUT"] == OUT,
        "incorrect B40 output directory"
    )

    namespace["main"]()


if __name__ == "__main__":
    main()
