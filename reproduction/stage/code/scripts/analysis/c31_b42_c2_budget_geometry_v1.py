#!/usr/bin/env python3

"""Nested paired-anchor budget ablation.

Anchor selection uses geometry only.
No REF2000 errors, eigenvalues or modes enter selection.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path.cwd().resolve()

BASE = ROOT / "results/learning/global_pinn"

FREEZE = ROOT / (
    "results/analysis/"
    "C31_B42_C2_N042_FINAL_3SEEDS_V1"
)

TRAIN = ROOT / (
    "assets/anchors/C31_B42/"
    "B42_PAIRED_RELEASE_V1"
)

OLD34 = ROOT / (
    "assets/anchors/C26_B34_wcr08_v1/"
    "C12D_ANCHORS_B_N034.csv"
)

ATLAS = BASE / (
    "C31_B42_ATLAS_C2_V1/inputs"
)

PHYS = BASE / (
    "C31_B42_STRICT_JOINT_V1/inputs"
)

OUT = ROOT / (
    "assets/anchors/C31_B42/"
    "C31_B42_C2_N_ABLATION_V1"
)

BUDGETS = {
    42: 34,
    38: 31,
    34: 28,
    30: 24,
    26: 21,
    22: 18,
}

MIN_LOCAL = 8
MIN_SHARED = 3

SEEDS = [34567, 12345, 54321]


def sha(p):

    h = hashlib.sha256()

    with Path(p).open("rb") as f:

        for b in iter(
            lambda: f.read(1 << 20), b""
        ):

            h.update(b)

    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, record):

    with Path(p).open("x") as f:

        json.dump(
            record, f,
            indent=2, allow_nan=False
        )

        f.write("\n")


def rel(p):
    return str(Path(p).relative_to(ROOT))


assert not OUT.exists()

freeze_path = FREEZE / "FINAL_BASELINE_MANIFEST.json"

assert sha(freeze_path) == (
    "1382d94e6f42c483da2655f907effeedb"
    "a39de168841ff77582f2011122ad0f3"
)

freeze = read(freeze_path)

assert freeze["status"] == (
    "FINAL_N042_3SEEDS_BASELINE_FROZEN"
)

assert freeze["unique_paired_anchors"] == 42
assert freeze["spectral_only_anchors"] == 0

assert freeze["predictive_robustness_pass"]

# ------------------------------------------------------
# GEOMETRY ONLY
# ------------------------------------------------------

csv_path = TRAIN / "TRAIN_B_42.csv"

train_geometry = pd.read_csv(
    csv_path,
    usecols=["global_index", "Mach", "alpha"]
)

old_geometry = pd.read_csv(
    OLD34,
    usecols=["global_index", "Mach", "alpha"]
)

assert len(train_geometry) == 42
assert len(old_geometry) == 34

assert train_geometry.global_index.nunique() == 42
assert old_geometry.global_index.nunique() == 34

gids = train_geometry.global_index.to_numpy()

A = train_geometry[
    ["Mach", "alpha"]
].to_numpy(np.float64)

old_ids = set(
    old_geometry.global_index.tolist()
)

assert old_ids.issubset(set(gids))

old_mask = np.isin(gids, list(old_ids))

assert int(old_mask.sum()) == 34
assert int((~old_mask).sum()) == 8

old_indexed = (
    old_geometry.set_index("global_index")
    .loc[gids[old_mask], ["Mach", "alpha"]]
    .to_numpy()
)

assert np.allclose(
    old_indexed,
    A[old_mask],
    rtol=0, atol=1e-12
)

geometry_path = ATLAS / "ATLAS_PARTITION.npz"

gm = read(ATLAS / "ATLAS_MANIFEST.json")

assert sha(geometry_path) == (
    gm["artifacts"][geometry_path.name]
)

with np.load(
    geometry_path,
    allow_pickle=False
) as z:

    part = {
        k: z[k].copy()
        for k in z.files
    }

assert np.array_equal(
    gids, part["global_index"]
)

assert np.allclose(
    A, part["anchor_xy"],
    rtol=0, atol=1e-12
)

X = part["physics_xy"]

assert X.shape == (4201, 2)

pm = read(PHYS / "PHYS_MANIFEST.json")

assert pm["n_classical_labels"] == 0

assert sha(PHYS / "PHYS_COORDS.csv") == (
    pm["coordinate_sha256"]
)

pool = pd.read_csv(
    PHYS / "PHYS_COORDS.csv"
)

assert list(pool.columns) == ["Mach", "alpha"]

assert np.allclose(
    X, pool.to_numpy(),
    rtol=0, atol=1e-12
)

am = [
    part[f"anchor_mask_{e}"].astype(bool)
    for e in (0, 1)
]

xm = [
    part[f"physics_mask_{e}"].astype(bool)
    for e in (0, 1)
]

shared = am[0] & am[1]

assert [int(m.sum()) for m in am] == [21, 27]
assert int(shared.sum()) == 6

assert np.all(am[0] | am[1])


def geom(x):

    x = np.asarray(x)

    assert np.isfinite(x).all()
    assert np.all(x[:, 1] > 0)

    return np.column_stack([
        x[:, 0] / 1.493,
        np.log(x[:, 1] / .001) / np.log(999.),
    ])


ZA = geom(A)
ZX = geom(X)

# Precompute every physics-to-anchor distance.

D = np.linalg.norm(
    ZX[:, None, :] - ZA[None, :, :],
    axis=2
)

assert D.shape == (4201, 42)

# Protect local extrema in Mach and log(alpha).

protected = set()

for e in (0, 1):

    ids = np.flatnonzero(am[e])

    for axis in (0, 1):

        protected.add(int(
            ids[np.argmin(ZA[ids, axis])]
        ))

        protected.add(int(
            ids[np.argmax(ZA[ids, axis])]
        ))

print(
    "PROTECTED_GIDS",
    sorted(int(gids[i]) for i in protected)
)


def coverage(keep):

    result = {}

    masks = {
        "global": (
            np.ones(len(X), dtype=bool),
            keep
        ),
        "pretrain": (
            np.ones(len(X), dtype=bool),
            keep & old_mask
        ),
        "expert0": (
            xm[0], keep & am[0]
        ),
        "expert1": (
            xm[1], keep & am[1]
        ),
    }

    for name, (rows, cols) in masks.items():

        assert rows.any()
        assert cols.any()

        nearest = D[np.ix_(
            rows, cols
        )].min(axis=1)

        result[name] = {
            "median": float(np.median(nearest)),
            "p95": float(np.quantile(nearest, .95)),
            "max": float(nearest.max()),
        }

    return result


def counts(keep):

    return {
        "unique": int(keep.sum()),
        "pretrain": int((keep & old_mask).sum()),
        "added": int((keep & ~old_mask).sum()),
        "local0": int((keep & am[0]).sum()),
        "local1": int((keep & am[1]).sum()),
        "shared": int((keep & shared).sum()),
    }


def eligible(keep):

    c = counts(keep)

    return (
        c["local0"] >= MIN_LOCAL
        and c["local1"] >= MIN_LOCAL
        and c["shared"] >= MIN_SHARED
        and all(keep[i] for i in protected)
    )


keep = np.ones(42, dtype=bool)

reference_coverage = coverage(keep)


def rank(keep, removed):

    c = coverage(keep)

    # Relative deterioration with respect to N42.
    # Equal treatment of the two experts.

    p95_ratio = [
        c[k]["p95"]
        / max(reference_coverage[k]["p95"], 1e-15)
        for k in c
    ]

    max_ratio = [
        c[k]["max"]
        / max(reference_coverage[k]["max"], 1e-15)
        for k in c
    ]

    return (
        max(max_ratio),
        max(p95_ratio),
        sum(p95_ratio),
        sum(max_ratio),
        int(gids[removed]),
    )


subsets = {
    42: keep.copy()
}

removals = []

for N, Npre in BUDGETS.items():

    if N == 42:
        continue

    Nnew = N - Npre

    while int(keep.sum()) > N:

        current = counts(keep)

        candidates = []

        for i in np.flatnonzero(keep):

            if i in protected:
                continue

            if (
                old_mask[i]
                and current["pretrain"] <= Npre
            ):
                continue

            if (
                not old_mask[i]
                and current["added"] <= Nnew
            ):
                continue

            proposal = keep.copy()
            proposal[i] = False

            if not eligible(proposal):
                continue

            candidates.append((
                rank(proposal, i),
                int(i),
                proposal
            ))

        if not candidates:

            raise RuntimeError(
                f"No valid geometry-only removal "
                f"for target N={N}. "
                f"Current counts={current}. "
                "No release has been created."
            )

        score, removed, keep = min(
            candidates,
            key=lambda r: r[0]
        )

        removals.append({
            "target_budget": N,
            "remaining_budget": int(keep.sum()),
            "removed_gid": int(gids[removed]),
            "from_pretraining_set": bool(
                old_mask[removed]
            ),
            "rank": list(score),
            "counts_after": counts(keep),
        })

    c = counts(keep)

    assert c["unique"] == N
    assert c["pretrain"] == Npre
    assert c["added"] == Nnew

    assert eligible(keep)

    subsets[N] = keep.copy()

    print("GEOMETRY_SELECTED", N, c)


# Verify exact nestedness.

budgets = list(BUDGETS)

for larger, smaller in zip(
    budgets[:-1], budgets[1:]
):

    assert not np.any(
        subsets[smaller] & ~subsets[larger]
    )

    assert not np.any(
        (subsets[smaller] & old_mask)
        & ~(subsets[larger] & old_mask)
    )

print("ALL_NESTED_SUBSETS_PASS")

# ------------------------------------------------------
# MATERIALIZE LABELS ONLY AFTER GEOMETRY IS LOCKED.
# ------------------------------------------------------

tm = read(TRAIN / "MANIFEST.json")

for k in (
    "n_unique_anchors",
    "n_spectral_anchors",
    "n_modal_anchors",
):

    assert tm[k] == 42

assert tm["n_spectral_only_anchors"] == 0

for name, digest in tm["artifact_sha256"].items():

    assert sha(TRAIN / name) == digest

a = pd.read_csv(csv_path)
a34 = pd.read_csv(OLD34)

with np.load(
    TRAIN / "TRAIN_B_42_MODES.npz",
    allow_pickle=False
) as z:

    paired = {
        k: z[k].copy()
        for k in z.files
    }

assert np.array_equal(
    paired["global_index"], gids
)

assert paired["p_real"].shape == (42, 751)
assert paired["p_imag"].shape == (42, 751)

anchor_keys = {
    "global_index",
    "Mach",
    "alpha",
    "cr",
    "ci",
    "p_real",
    "p_imag",
}

assert anchor_keys.issubset(paired)

# Fail closed if another anchor-indexed tensor exists.

for k, v in paired.items():

    if v.ndim > 0 and v.shape[0] == 42:

        assert k in anchor_keys, (
            "Unclassified anchor tensor: " + k
        )

for k in anchor_keys:
    assert paired[k].shape[0] == 42

OUT.mkdir(parents=True, exist_ok=False)

selection_path = OUT / "GEOMETRY_SELECTION.json"

selection = {
    "status": "GEOMETRY_SELECTION_LOCKED",
    "seeds": SEEDS,
    "budgets": BUDGETS,
    "n_experts": 2,
    "routing_cut": .1,
    "min_local_anchors": MIN_LOCAL,
    "min_shared_anchors": MIN_SHARED,
    "protected_gids": sorted(
        int(gids[i]) for i in protected
    ),
    "selection_uses_REF2000": False,
    "selection_uses_classical_labels": False,
    "selection_uses_model_weights": False,
    "removals": removals,
    "subsets": {
        str(N): {
            "gids": gids[mask].tolist(),
            "pretrain_gids": gids[
                mask & old_mask
            ].tolist(),
            "counts": counts(mask),
            "coverage": coverage(mask),
        }
        for N, mask in subsets.items()
    },
}

write(selection_path, selection)

summary_rows = []
releases = {}

for N, mask in subsets.items():

    c = counts(mask)
    cv = coverage(mask)

    summary_rows.append({
        "N": N,
        "N_pretrain": c["pretrain"],
        "N_added": c["added"],
        "local0": c["local0"],
        "local1": c["local1"],
        "shared": c["shared"],
        "global_p95": cv["global"]["p95"],
        "global_max": cv["global"]["max"],
        "pretrain_p95": cv["pretrain"]["p95"],
        "expert0_p95": cv["expert0"]["p95"],
        "expert1_p95": cv["expert1"]["p95"],
        "expert0_max": cv["expert0"]["max"],
        "expert1_max": cv["expert1"]["max"],
    })

    if N == 42:
        continue

    d = OUT / f"N{N:03d}"

    d.mkdir()

    # Preserve the original anchor order.

    train_csv = d / f"TRAIN_B_{N}.csv"

    a.loc[mask].to_csv(
        train_csv, index=False, mode="x"
    )

    train_npz = d / f"TRAIN_B_{N}_MODES.npz"

    payload = {
        k: v[mask] if k in anchor_keys else v
        for k, v in paired.items()
    }

    with train_npz.open("xb") as f:

        np.savez_compressed(f, **payload)

    # Preserve the historical B34 pretraining
    # loader and its original modal slice references.

    pre_ids = set(gids[mask & old_mask])

    pre = a34.loc[
        a34.global_index.isin(pre_ids)
    ].copy()

    assert len(pre) == BUDGETS[N]
    assert set(pre.global_index) == pre_ids

    pre_csv = d / (
        f"C12D_ANCHORS_B_N{BUDGETS[N]:03d}.csv"
    )

    pre.to_csv(
        pre_csv, index=False, mode="x"
    )

    # Keep all physics collocations and ownership.
    # Restrict only the supervised-anchor arrays.

    anchor_part_keys = {
        "global_index",
        "anchor_xy",
        "anchor_owner",
        "anchor_mask_0",
        "anchor_mask_1",
    }

    assert anchor_part_keys.issubset(part)

    for k, v in part.items():

        if v.ndim > 0 and v.shape[0] == 42:

            assert k in anchor_part_keys, (
                "Unclassified geometry array: " + k
            )

    small_part = {
        k: v[mask] if k in anchor_part_keys else v
        for k, v in part.items()
    }

    partition_path = d / "ATLAS_PARTITION.npz"

    with partition_path.open("xb") as f:

        np.savez_compressed(f, **small_part)

    # Verify exact numerical preservation of labels.

    with np.load(
        train_npz,
        allow_pickle=False
    ) as z:

        for k in anchor_keys:

            assert np.array_equal(
                z[k], paired[k][mask]
            )

        assert np.array_equal(
            z["y"], paired["y"]
        )

    with np.load(
        partition_path,
        allow_pickle=False
    ) as z:

        assert np.array_equal(
            z["global_index"],
            gids[mask]
        )

        assert np.array_equal(
            z["physics_xy"], X
        )

        for e in (0, 1):

            assert np.array_equal(
                z[f"physics_mask_{e}"],
                part[f"physics_mask_{e}"]
            )

    artifacts = {
        p.name: sha(p)
        for p in (
            train_csv,
            train_npz,
            pre_csv,
            partition_path,
        )
    }

    record = {
        "status": "PAIRED_SUBSET_FROZEN_NOT_TRAINED",
        "branch": "B",
        "n_unique_anchors": N,
        "n_spectral_anchors": N,
        "n_modal_anchors": N,
        "n_spectral_only_anchors": 0,
        "pretrain_budget": BUDGETS[N],
        "n_experts": 2,
        "routing_cut": .1,
        "counts": c,
        "coverage": cv,
        "anchor_gids": gids[mask].tolist(),
        "pretrain_gids": sorted(
            int(i) for i in pre_ids
        ),
        "physics_coordinate_count": len(X),
        "physics_coordinate_sha256": sha(
            PHYS / "PHYS_COORDS.csv"
        ),
        "source_paired_release_sha256": sha(
            TRAIN / "MANIFEST.json"
        ),
        "source_atlas_sha256": sha(
            ATLAS / "ATLAS_MANIFEST.json"
        ),
        "geometry_selection_sha256": sha(
            selection_path
        ),
        "initialization_required": "FROM_SCRATCH",
        "historical_model_weights_allowed": False,
        "selection_uses_REF2000": False,
        "new_classical_calculations": 0,
        "artifact_sha256": artifacts,
    }

    mp = d / "SUBSET_MANIFEST.json"

    write(mp, record)

    releases[str(N)] = {
        "manifest": rel(mp),
        "sha256": sha(mp),
    }

    print(
        "PAIRED_SUBSET_PASS",
        N,
        "PRETRAIN", BUDGETS[N],
        "LOCAL", [c["local0"], c["local1"]],
        "SHARED", c["shared"]
    )


df = pd.DataFrame(summary_rows)

summary_path = OUT / "COVERAGE_SUMMARY.csv"

df.to_csv(
    summary_path,
    index=False,
    mode="x"
)

manifest = {
    "status": "N_ABLATION_GEOMETRY_FROZEN",
    "budgets": budgets,
    "new_budgets": budgets[1:],
    "seeds": SEEDS,
    "n_new_pipelines": 15,
    "n_experts": 2,
    "routing_cut": .1,
    "n42_baseline_sha256": sha(freeze_path),
    "geometry_selection_sha256": sha(selection_path),
    "coverage_summary_sha256": sha(summary_path),
    "subset_releases": releases,
    "selection_uses_REF2000": False,
    "new_classical_calculations": 0,
    "training_performed": False,
    "source_sha256": {
        rel(p): sha(p)
        for p in (
            Path(__file__).resolve(),
            freeze_path,
            TRAIN / "MANIFEST.json",
            csv_path,
            TRAIN / "TRAIN_B_42_MODES.npz",
            OLD34,
            ATLAS / "ATLAS_MANIFEST.json",
            geometry_path,
            PHYS / "PHYS_COORDS.csv",
            PHYS / "PHYS_MANIFEST.json",
        )
    },
}

write(
    OUT / "ABLATION_MANIFEST.json",
    manifest
)

files = [
    p for p in OUT.rglob("*")
    if p.is_file()
]

with (OUT / "SOURCES.sha256").open("x") as f:

    for p in sorted(files):

        f.write(f"{sha(p)}  {rel(p)}\n")

    for name, digest in sorted(
        manifest["source_sha256"].items()
    ):

        f.write(f"{digest}  {name}\n")

print("\n========== COVERAGE SUMMARY ==========")

print(df.to_string(
    index=False,
    float_format=lambda x: f"{x:.6g}"
))

print("\n========== FINAL STATUS ==========")

print(
    "ABLATION_MANIFEST_SHA256",
    sha(OUT / "ABLATION_MANIFEST.json")
)

print("N_ABLATION_GEOMETRY_FREEZE_PASS")
print("ALL_SUBSETS_STRICTLY_PAIRED")
print("NO_REF2000_USED_FOR_SELECTION")
print("NO_HISTORICAL_MODEL_WEIGHTS_LOADED")
print("NO_NEW_CLASSICAL_CALCULATIONS")
print("NO_TRAINING_PERFORMED")

