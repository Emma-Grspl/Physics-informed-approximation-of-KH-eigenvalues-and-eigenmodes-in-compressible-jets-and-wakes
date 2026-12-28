#!/usr/bin/env python3
"""C31 V31 geometry V3: four overlapping *sampling* strata.

The four labels are sampling protocols, not a disjoint partition of (Mach, alpha):
  low_alpha: alpha <= 0.1
  high_alpha: alpha >= 0.6
  subsonic: Mach < 1
  supersonic: Mach >= 1

Every generated coordinate is globally distinct. Geometry is fixed BEFORE PINN
inference or new classical calculations. No eigenvalue, mode, prediction or score
is read during generation. Original V31/V19/C11 assets are never modified.

Usage:
    python -B code/scripts/analysis/c31_v31_geometry_prepare_v3.py --audit
    python -B code/scripts/analysis/c31_v31_geometry_prepare_v3.py --prepare
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import c31_v31_final as v1

REGION_RULES = {
    "low_alpha": "alpha<=0.1",
    "high_alpha": "alpha>=0.6",
    "subsonic": "Mach<1.0",
    "supersonic": "Mach>=1.0",
}
BOUNDS = {"A": (0., 1.9, 0.001, 1.998),
          "B": (0., 1.49, 0.001, 0.998)}
MIN_SOURCE_SUPPORT = 50
EXCLUDE_DISTANCE = 0.0003
MAX_ATTEMPTS_PER_STRATUM = 1_000_000


def belongs(m: float, alpha: float, region: str) -> bool:
    if region == "low_alpha":
        return alpha <= 0.1
    if region == "high_alpha":
        return alpha >= 0.6
    if region == "subsonic":
        return m < 1.0
    if region == "supersonic":
        return m >= 1.0
    raise RuntimeError(f"Unknown sampling stratum: {region}")


def within_branch_bounds(m: float, alpha: float, branch: str) -> bool:
    lo_m, hi_m, lo_a, hi_a = BOUNDS[branch]
    return lo_m < m < hi_m and lo_a < alpha < hi_a


def get_xy(rows, branch):
    arr = np.asarray([
        (float(row["Mach"]), float(row["alpha"]))
        for row in rows if row["branch"] == branch
    ], dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(arr).all():
        raise RuntimeError(f"Non-finite {branch} coordinates")
    return arr


def gather_support():
    v1.preflight()
    if tuple(v1.REGIONS) != tuple(REGION_RULES):
        raise RuntimeError("Frozen V31 region-label contract unexpected")
    if v1.BASE.exists() or v1.BASE.is_symlink():
        raise RuntimeError(f"STOP: V31 already exists; refusing overwrite: {v1.BASE}")

    index_rows = v1.readcsv(v1.INDEX)
    if not index_rows or not {"Mach", "alpha", "branch"}.issubset(index_rows[0]):
        raise RuntimeError("C11 coordinate index is missing required columns")

    support = {}
    sources = {}
    for branch in "AB":
        old = get_xy(index_rows, branch)
        test_rows = v1.readcsv(v1.V19 / f"TEST_{branch}_2000.csv")
        if len(test_rows) != 2000:
            raise RuntimeError(f"V19 {branch} does not contain 2000 coordinates")
        oldtest = np.asarray(
            [(float(r["Mach"]), float(r["alpha"])) for r in test_rows],
            dtype=np.float64,
        ).reshape(-1, 2)
        if not np.isfinite(oldtest).all():
            raise RuntimeError(f"Non-finite V19 {branch} coordinates")
        if len(old) < 500:
            raise RuntimeError(f"Insufficient C11 {branch} support: {len(old)}")
        sources[branch] = (old, oldtest)
        support[branch] = {}
        print(f"BRANCH {branch}: C11 total={len(old)}, V19 total={len(oldtest)}")
        for region in v1.REGIONS:
            a = old[np.asarray([belongs(m, x, region) for m, x in old])]
            b = oldtest[np.asarray([belongs(m, x, region) for m, x in oldtest])]
            # The original C11 geometry is preferred. V19 contributes coordinates
            # only if C11 cannot support this particular sampling stratum.
            if len(a) >= MIN_SOURCE_SUPPORT:
                selected, source = "C11_GEOMETRY", a
            elif len(b) >= MIN_SOURCE_SUPPORT:
                selected, source = "V19_COORDINATES_ONLY", b
            else:
                raise RuntimeError(
                    f"Insufficient {branch}/{region}: C11={len(a)} "
                    f"V19={len(b)}; geometry NOT created"
                )
            support[branch][region] = {
                "C11_count": len(a),
                "V19_count": len(b),
                "source": selected,
                "source_coordinates": source,
            }
            print(f"  {region:11s} C11={len(a):5d} V19={len(b):5d} "
                  f"selected={selected}")
    print("V31 V3 SUPPORT AUDIT PASS: regions are OVERLAPPING sampling strata")
    return sources, support


def sample(sources, support):
    rng = np.random.default_rng(v1.RNG_SEED)
    records = []
    seen = set()
    for branch in "AB":
        historical, v19 = sources[branch]
        historical_tree, v19_tree = cKDTree(historical), cKDTree(v19)
        for region in v1.REGIONS:
            parents = support[branch][region]["source_coordinates"]
            accepted = 0
            attempts = 0
            while accepted < v1.N_PER_REGION:
                attempts += 1
                if attempts > MAX_ATTEMPTS_PER_STRATUM:
                    raise RuntimeError(
                        f"Sampling exhausted for {branch}/{region}; "
                        "V31 geometry NOT committed"
                    )
                parent = parents[int(rng.integers(len(parents)))]
                displacement = float(rng.uniform(0.0015, 0.0065))
                angle = float(rng.uniform(0, 2 * np.pi))
                m = float(parent[0] + displacement * math.cos(angle))
                alpha = float(parent[1] + displacement * math.sin(angle))
                if not within_branch_bounds(m, alpha, branch):
                    continue
                if not belongs(m, alpha, region):
                    continue
                if historical_tree.query((m, alpha))[0] < EXCLUDE_DISTANCE:
                    continue
                if v19_tree.query((m, alpha))[0] < EXCLUDE_DISTANCE:
                    continue
                key = (round(m, 10), round(alpha, 10))
                if key in seen:
                    continue
                seen.add(key)
                records.append({
                    "sample_id": len(records),
                    "branch": branch,
                    # 'region' means sampling stratum, NOT unique physical domain.
                    "region": region,
                    "Mach": f"{m:.10f}",
                    "alpha": f"{alpha:.10f}",
                })
                accepted += 1
            print(f"GENERATED {branch}/{region}: {accepted} coordinates; "
                  f"draws={attempts}")
    if len(records) != 4000 or len(seen) != 4000:
        raise RuntimeError("Incorrect sample count or duplicate coordinates")
    return records


def precommit(records, support):
    if v1.BASE.exists() or v1.BASE.is_symlink():
        raise RuntimeError("V31 already exists; refusing to overwrite")
    v1.BASE.parent.mkdir(parents=True, exist_ok=True)
    # Stage both files before publishing the new V31 directory.
    staging = Path(tempfile.mkdtemp(
        prefix=".C31_V31_GEO_V3_STAGING_", dir=v1.BASE.parent,
    ))
    try:
        geometry = staging / "GEOMETRY_V31_4000.csv"
        with geometry.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=(
                "sample_id", "branch", "region", "Mach", "alpha"
            ))
            writer.writeheader()
            writer.writerows(records)

        manifest = {
            "campaign": "C31_V31_FINAL_INDEPENDENT_V1",
            "geometry_revision": "GEOMETRY_PREPARE_V3_OVERLAPPING_SAMPLING_STRATA",
            "seed": v1.RNG_SEED,
            "n": 4000,
            "per_branch": 2000,
            "per_region_per_branch": v1.N_PER_REGION,
            "geometry_sha256": v1.hashfile(geometry),
            "C11_geometry_index_sha256": v1.hashfile(v1.INDEX),
            "V19_geometry_inputs_sha256": {
                b: v1.hashfile(v1.V19 / f"TEST_{b}_2000.csv")
                for b in "AB"
            },
            "baseline_checkpoint_sha256": v1.SHA,
            "sampling_strata": REGION_RULES,
            "strata_note": (
                "Strata overlap as geometric sets. Each row is assigned to its "
                "generation stratum, and all 4000 coordinates are unique. "
                "500 samples per stratum per branch is an intentional "
                "stratified design, not a mutually exclusive domain partition."
            ),
            "sampling_source_by_branch_stratum": {
                b: {
                    region: {
                        k: v for k, v in details.items()
                        if k != "source_coordinates"
                    }
                    for region, details in support[b].items()
                }
                for b in "AB"
            },
            "method": (
                "Perturb C11 coordinate geometry (or V19 coordinates only "
                "for sparse C11 strata) with a new fixed RNG; exclude "
                "points within 0.0003 Euclidean Mach-alpha units of ALL "
                "C11 and V19 coordinates. No spectral/modal labels, PINN "
                "outputs, or metrics inspected during preparation."
            ),
            "final_test_intent": (
                "Do not train, tune, select seeds/models or adjust thresholds "
                "based on this test; new classical labels independently QC'd."
            ),
            "classical_certification_policy": (
                "Do not replace points that fail certification; report all 4000"
            ),
            "limitations": (
                "Fresh coordinates, but geometric distribution conditioned "
                "on C11/V19 support; not uniformly sampled from a full "
                "rectangular domain; classical results remain unvalidated "
                "until independent certification."
            ),
        }
        v1.jwrite_new(staging / "PRECOMMIT_V31.json", manifest)
        # All data are staged and validated before BASE appears.
        with geometry.open(newline="") as f:
            check = list(csv.DictReader(f))
        if (len(check) != 4000
                or [int(r["sample_id"]) for r in check] != list(range(4000))
                or len({(r["Mach"], r["alpha"]) for r in check}) != 4000):
            raise RuntimeError("Staged V31 geometry verification failed")
        if v1.BASE.exists() or v1.BASE.is_symlink():
            raise RuntimeError("V31 created concurrently; refusing overwrite")
        staging.rename(v1.BASE)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    v1.check_geo()
    print("V31 GEOMETRY V3 PRECOMMITTED SUCCESSFULLY", flush=True)


def main():
    parser = argparse.ArgumentParser()
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--audit", action="store_true")
    choices.add_argument("--prepare", action="store_true")
    opts = parser.parse_args()
    sources, support = gather_support()
    if opts.audit:
        print("V31 V3 READ-ONLY: no geometry committed")
    else:
        records = sample(sources, support)
        precommit(records, support)


if __name__ == "__main__":
    main()
