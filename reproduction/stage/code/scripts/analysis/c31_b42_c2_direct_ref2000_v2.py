#!/usr/bin/env python3

"""Locked C2 direct inference on historical V55 REF2000 B.

Read-only model evaluation.
No optimization, shooting or test-driven selection.
"""

from pathlib import Path
import hashlib
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import torch

from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

AN = ROOT / "results/analysis"

OUT = AN / "C31_B42_C2_DIRECT_REF2000_V2"

V55 = AN / "C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1"

V57 = AN / "C31_V57_PINN_DIRECT_AB_V1/B"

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


def need(ok, msg):

    if not bool(ok):
        raise RuntimeError("C2_REF_STOP: " + msg)


def sha(p):

    h = hashlib.sha256()

    with Path(p).open("rb") as f:

        for block in iter(
            lambda: f.read(1 << 20), b""
        ):

            h.update(block)

    return h.hexdigest()


def json_new(path, record):

    with Path(path).open("x") as f:

        json.dump(
            record, f,
            indent=2, allow_nan=False
        )

        f.write("\n")


def stats(v):

    v = np.asarray(v)

    need(np.isfinite(v).all(),
         "nonfinite statistics")

    return {
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p95": float(np.quantile(v, .95)),
        "p99": float(np.quantile(v, .99)),
        "max": float(v.max()),
    }


torch.set_num_threads(1)

need(torch.cuda.is_available(),
     "CUDA unavailable")

device = torch.device("cuda")

selection_path = OUT / "CANDIDATE_SELECTION.json"

s = json.loads(selection_path.read_text())

need(
    s["status"] == "CANDIDATE_LOCKED_BEFORE_REF2000",
    "candidate not locked"
)

need(s["selected_block"] == 17,
     "wrong selected block")

need(s["routing_cut"] == .1,
     "routing changed")

need(
    s["selection_uses_reference_test_labels"] is False,
    "invalid selection provenance"
)

cp = ROOT / s["checkpoint"]

need(sha(cp) == s["checkpoint_sha256"],
     "candidate checkpoint changed")

need(
    sha(ROOT / s["physics_manifest"])
    == s["physics_manifest_sha256"],
    "physics manifest changed"
)

need(not (OUT / "RESULTS").exists(),
     "evaluation already exists")

A, C, P, y_train, gids, X, original, parent, part = (
    L.load_atlas()
)

need(
    s["geometry_sha256"] == L.GEOMETRY_SHA
    and s["paired_release_sha256"] == J.DATA_SHA,
    "geometry or dataset provenance mismatch"
)

need(A.shape == (42, 2),
     "TRAIN coordinates changed")

need(P.shape == (42, 376),
     "TRAIN modes changed")

ck = torch.load(
    cp, map_location="cpu",
    weights_only=False
)

need(ck["branch"] == "B", "wrong branch")
need(ck["budget"] == 42, "wrong budget")
need(ck["n_experts"] == 2, "wrong expert count")
need(ck["block"] == 17, "wrong block")
need(ck["config"] == J.CFG, "wrong model config")

need(
    ck["spectral_anchors"]
    == ck["modal_anchors"] == 42
    and ck["spectral_only_anchors"] == 0,
    "wrong supervision"
)

need(
    ck["geometry_sha256"] == L.GEOMETRY_SHA
    and ck["paired_release_sha256"] == J.DATA_SHA
    and ck["original_B34_sha256"] == J.PARENT_SHA,
    "checkpoint ancestry mismatch"
)

models = []

for e in (0, 1):

    model = J.make_model(original, device)

    model.load_state_dict(
        ck["models"][f"expert_{e}"],
        strict=True
    )

    model.eval()

    for p in model.parameters():
        p.requires_grad_(False)

    models.append(model)

del ck

b34 = J.make_model(original, device)
b34.eval()

for p in b34.parameters():
    p.requires_grad_(False)


def T(x):
    return J.T(x, device)


@torch.no_grad()
def predict(model, xy, y):

    cr, ci = model.eigenvalue(
        T(xy[:, 0:1]),
        T(xy[:, 1:2])
    )

    c = (
        cr.cpu().numpy().reshape(-1)
        + 1j*ci.cpu().numpy().reshape(-1)
    )

    chunks = []

    for start in range(0, len(xy), 8):

        q = xy[start:start+8]

        pr, pi = J.predict_modes(
            model,
            T(q[:, 0:1]),
            T(q[:, 1:2]),
            y, device
        )

        chunks.append(
            pr.cpu().numpy()
            + 1j*pi.cpu().numpy()
        )

    p = np.concatenate(chunks, axis=0)

    need(np.isfinite(c).all(),
         "invalid spectral predictions")

    need(np.isfinite(p).all(),
         "invalid modal predictions")

    return c, p


def evaluate(c, p, cref, pref):

    ec = (
        np.abs(c-cref)
        / np.maximum(np.abs(cref), 1e-12)
    )

    phase = np.angle(
        np.sum(np.conj(pref)*p, axis=1)
    )

    norm = np.linalg.norm(pref, axis=1)

    need(np.all(norm > 0),
         "zero reference mode norm")

    ep_direct = (
        np.linalg.norm(p-pref, axis=1)
        / norm
    )

    ep = (
        np.linalg.norm(
            p*np.exp(-1j*phase[:, None])-pref,
            axis=1
        ) / norm
    )

    spec = ec < .02
    mode = ep < .05
    positive = c.imag > 0

    return {
        "spectral_error": ec,
        "modal_error": ep,
        "modal_direct_error": ep_direct,
        "cr_absolute_error": (
            np.abs(c.real-cref.real)
        ),
        "ci_absolute_error": (
            np.abs(c.imag-cref.imag)
        ),
        "ci_relative_error": (
            np.abs(c.imag-cref.imag)
            / np.maximum(
                np.abs(cref.imag), 1e-30
            )
        ),
        "spectral_pass": spec,
        "modal_pass": mode,
        "positive_pass": positive,
        "joint_pass": spec & mode,
        "joint_positive_pass": (
            spec & mode & positive
        ),
    }


# Replay TRAIN before opening REF2000.

for e in (0, 1):

    mask = part[f"anchor_mask_{e}"]

    c, p = predict(
        models[e], A[mask], y_train
    )

    d = evaluate(
        c, p, C[mask], P[mask]
    )

    need(
        d["joint_positive_pass"].all(),
        f"TRAIN replay failed for expert {e}"
    )

    print(
        "C2_TRAIN_REPLAY",
        e,
        int(mask.sum()), "/", int(mask.sum()),
        flush=True
    )

print("C2_LOCKED_TRAIN_REPLAY_PASS", flush=True)


# Reference provenance.

v55_manifest = (
    V55 / "MANIFEST_V55_QC_PROVISIONAL.json"
)

vm = json.loads(v55_manifest.read_text())

need(
    vm["final_geometry_sha256"]
    == "2b4ec3f3fa2810b63ec45a414927b773c9113f2a7f055bd60173827c86f93d57",
    "unexpected V55 geometry"
)

csv_path = (
    V55 / "CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv"
)

npz_path = (
    V55 / "MODES_B_2000_QC_PROVISIONAL.npz"
)

for f in (csv_path, npz_path):

    need(
        sha(f) == vm["output_sha256"][f.name],
        "reference artifact SHA mismatch: " + f.name
    )

need(
    sha(csv_path)
    == "1e4f23404ce26acf5a96c13254151d2c8d3b98033f3064eb462539a9c42380ee",
    "unexpected V55 reference CSV"
)

df = pd.read_csv(csv_path)

need(len(df) == 4000, "wrong reference size")

df = df.loc[df.branch == "B"].copy()

df = df.sort_values("sample_id").reset_index(drop=True)

ids = df.sample_id.to_numpy()

need(
    np.array_equal(ids, np.arange(2000, 4000)),
    "wrong B reference IDs"
)

xy = df[["Mach", "alpha"]].to_numpy(float)

cref = (
    df.cr_ref.to_numpy(float)
    + 1j*df.ci_ref.to_numpy(float)
)

need(np.isfinite(xy).all(),
     "invalid reference coordinates")

need(np.isfinite(cref).all(),
     "invalid reference spectra")

need(np.all(cref.imag > 0),
     "unexpected nonpositive reference ci")

need(len(np.unique(xy, axis=0)) == 2000,
     "duplicate reference coordinates")

# Explicit separation from both paired TRAIN
# and physics-coordinate support.

for label, q in (
    ("TRAIN42", A),
    ("PHYS4201", X),
):

    distances, _ = cKDTree(q).query(
        xy, p=np.inf
    )

    need(
        np.all(distances > 1e-10),
        "REF overlap with " + label
    )

    print(
        "REF_EXCLUSION_PASS", label,
        "MIN_DISTANCE", distances.min()
    )

with np.load(
    npz_path, allow_pickle=False
) as z:

    print("V55_MODAL_KEYS", z.files)

    need(
        np.array_equal(z["sample_id"], ids),
        "modal sample ordering mismatch"
    )

    y = z["y"].copy()

    pref = (
        z["p_real"] + 1j*z["p_imag"]
    )

need(y.ndim == 1, "invalid reference grid")

need(
    pref.shape == (2000, len(y)),
    "reference modal dimensions mismatch"
)

need(np.isfinite(pref).all(),
     "nonfinite reference modes")

need(
    y.ndim == 1
    and len(y) >= 2
    and np.isfinite(y).all()
    and np.all(np.diff(y) > 0),
    "invalid native V55 modal grid"
)

print(
    "V55_NATIVE_GRID",
    "N", len(y),
    "MIN", float(y.min()),
    "MAX", float(y.max()),
    "DY_MIN", float(np.diff(y).min()),
    "DY_MAX", float(np.diff(y).max()),
    flush=True
)

# Common gauge p(1)=1.
# Verify historical equivalence using B34 replay.

j1 = int(np.argmin(np.abs(y-1.)))

need(abs(y[j1]-1.) < 1e-10,
     "gauge point missing")

gauge = pref[:, j1]

need(np.all(np.abs(gauge) > 1e-12),
     "invalid modal gauge")

pref = pref / gauge[:, None]


# Historical V57 pointwise reference.

old_manifest = V57 / "RUN_SUMMARY.json"

old = json.loads(old_manifest.read_text())

need(
    old["branch"] == "B"
    and old["n_predicted"] == 2000,
    "unexpected V57 summary"
)

need(
    old["checkpoint_sha256"] == J.PARENT_SHA,
    "V57 checkpoint is not B34"
)

need(
    old["source_geometry_sha256"]
    == vm["final_geometry_sha256"],
    "V55/V57 geometry mismatch"
)

for name, digest in old["artifacts_sha256"].items():

    need(
        sha(V57 / name) == digest,
        "V57 artifact changed"
    )

old_csv = V57 / "PINN_DIRECT_B_2000.csv"

old_df = pd.read_csv(old_csv)

need(
    np.array_equal(
        old_df.sample_id.to_numpy(), ids
    ),
    "V57 IDs changed"
)

for col in ("Mach", "alpha", "cr_ref", "ci_ref"):

    need(
        np.allclose(
            old_df[col].to_numpy(float),
            df[col].to_numpy(float),
            rtol=0, atol=1e-9
        ),
        "V57 reference mismatch: " + col
    )

print("V55_V57_PROVENANCE_PASS", flush=True)


# B34 control run: verify pointwise metrics.

c_old, p_old = predict(b34, xy, y)

e_old = evaluate(
    c_old, p_old, cref, pref
)

replay = {
    "cr_pred": c_old.real,
    "ci_pred": c_old.imag,
    "complex_rel_err": e_old["spectral_error"],
    "mode_phase_relative_l2": e_old["modal_error"],
}

for col, values in replay.items():

    previous = old_df[col].to_numpy(float)

    delta = np.abs(values-previous)

    print(
        "B34_REPLAY", col,
        "MAX_ABSOLUTE_DELTA", delta.max(),
        flush=True
    )

    need(
        np.allclose(
            values, previous,
            rtol=1e-6, atol=1e-8
        ),
        "historical metric replay mismatch: " + col
    )

need(
    int(e_old["spectral_pass"].sum()) == 1545
    and int(e_old["modal_pass"].sum()) == 2000
    and int(e_old["joint_pass"].sum()) == 1545
    and int(e_old["joint_positive_pass"].sum()) == 1544,
    "historical B34 success counts changed"
)

print("B34_V57_POINTWISE_REPLAY_PASS", flush=True)

del p_old, b34


# Evaluate only the locked C2 candidate.

owner = (xy[:, 1] > .1).astype(int)

pred_c = np.empty(
    len(xy), dtype=np.complex128
)

pred_p = np.empty(
    pref.shape, dtype=np.complex128
)

for e in (0, 1):

    mask = owner == e

    if not mask.any():
        continue

    c, p = predict(
        models[e], xy[mask], y
    )

    pred_c[mask] = c
    pred_p[mask] = p

    print(
        "C2_REF_EXPERT_INFERENCE",
        e, int(mask.sum()), flush=True
    )

errors = evaluate(
    pred_c, pred_p, cref, pref
)


def summarize(mask):

    result = {"n": int(mask.sum())}

    for k in (
        "spectral_pass",
        "modal_pass",
        "positive_pass",
        "joint_pass",
        "joint_positive_pass",
    ):

        result[k] = int(
            errors[k][mask].sum()
        )

    for k in (
        "spectral_error",
        "modal_error",
        "modal_direct_error",
        "cr_absolute_error",
        "ci_absolute_error",
        "ci_relative_error",
    ):

        result[k] = stats(
            errors[k][mask]
        )

    result["negative_ci"] = int(
        (pred_c.imag[mask] < 0).sum()
    )

    return result


overall = summarize(
    np.ones(len(xy), dtype=bool)
)

by_expert = {
    str(e): summarize(owner == e)
    for e in (0, 1)
    if (owner == e).any()
}

# Record extrapolation relative to the inherited
# normalization box without changing coordinates.

outside_cfg = (
    (xy[:, 0] < J.CFG["M_min"])
    | (xy[:, 0] > J.CFG["M_max"])
    | (xy[:, 1] < J.CFG["alpha_min"])
    | (xy[:, 1] > J.CFG["alpha_max"])
)

table = df[[
    "sample_id", "branch", "Mach", "alpha",
    "cr_ref", "ci_ref",
]].copy()

table["expert"] = owner
table["cr_pred"] = pred_c.real
table["ci_pred"] = pred_c.imag
table["outside_normalization_box"] = outside_cfg

for k, v in errors.items():
    table[k] = v

for k in (
    "spectral_pass",
    "modal_pass",
    "joint_pass",
    "joint_positive_pass",
):

    table["B34_" + k] = e_old[k]

gain = (
    errors["joint_pass"]
    & ~e_old["joint_pass"]
)

loss = (
    ~errors["joint_pass"]
    & e_old["joint_pass"]
)

results = OUT / "RESULTS"

results.mkdir(exist_ok=False)

pointwise = results / "POINTWISE_B_2000.csv"

table.to_csv(
    pointwise, index=False, mode="x"
)

modes = results / "PREDICTED_MODES_B_2000.npz"

with modes.open("xb") as f:

    np.savez_compressed(
        f,
        sample_id=ids,
        Mach=xy[:, 0],
        alpha=xy[:, 1],
        expert=owner,
        y=y,
        cr=pred_c.real,
        ci=pred_c.imag,
        p_real=pred_p.real,
        p_imag=pred_p.imag
    )

summary = {
    "status": "DIRECT_EVALUATION_COMPLETE",
    "checkpoint_sha256": sha(cp),
    "selection_sha256": sha(selection_path),
    "geometry_sha256": L.GEOMETRY_SHA,
    "paired_release_sha256": J.DATA_SHA,
    "source_geometry_sha256": vm[
        "final_geometry_sha256"
    ],
    "reference_csv_sha256": sha(csv_path),
    "reference_modes_sha256": sha(npz_path),
    "historical_B34_replay_pass": True,
    "supervision": {
        "unique_coordinates": 42,
        "spectral": 42,
        "modal": 42,
        "spectral_only": 0,
    },
    "overall": overall,
    "by_expert": by_expert,
    "gained_vs_B34": int(gain.sum()),
    "lost_vs_B34": int(loss.sum()),
    "outside_normalization_box": int(
        outside_cfg.sum()
    ),
    "target_99pct_pass": (
        overall["joint_pass"] >= 1980
    ),
    "target_99pct_positive_pass": (
        overall["joint_positive_pass"] >= 1980
    ),
    "trainer_updates": 0,
    "new_classical_calculations": 0,
    "reference_status": (
        "V55_CONSOLIDATED_QC_PROVISIONAL"
    ),
    "independent_blind_validation": False,
    "artifacts_sha256": {
        pointwise.name: sha(pointwise),
        modes.name: sha(modes),
    },
}

json_new(
    results / "RUN_SUMMARY.json",
    summary
)

print(
    json.dumps(summary, indent=2),
    flush=True
)

print("C2_DIRECT_REF2000_COMPLETE", flush=True)

