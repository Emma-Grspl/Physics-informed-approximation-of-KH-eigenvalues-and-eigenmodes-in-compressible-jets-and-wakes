#!/usr/bin/env python3
"""Read-only re-audit of frozen C31-V3 first PINN-seeded attempts.

No shooting, model loading, checkpoint changes, or reference-informed acceptance.
A: replay the previously validated A42 adaptive boundary QC.
B: report C11 modal diagnostic baselines; NO B acceptance relaxation.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "results/analysis/C31_pilot20_v3"
INDEX = ROOT / "assets/manifests/classical_global_v1/C11_MODAL_PRODUCTION_INDEX.csv"
MODES = ROOT / "classical_ref/modal/C11/slices"
OUT = ROOT / "results/analysis/C31_qc_replay_v4"
EXPECTED = {
    "A": "d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa",
    "B": "b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509",
}


def require(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)


def sha_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def safe_float(value):
    if value is None:
        return None
    x = float(value)
    return x if math.isfinite(x) else None


def historical_a42_boundary(alpha):
    return max(0.01, 1.3 * math.exp(-10.0 * float(alpha)))


def qc_replay_A(original_qc, alpha, amplitude, root_verified):
    """Original QC, replacing ONLY A's boundary rule by frozen A42 rule."""
    checks = dict(original_qc)
    require(set(checks) == {"matching", "parity", "center", "symmetry", "phase", "boundary"},
            f"Unexpected C31 QC keys: {list(checks)}")
    checks["boundary"] = bool(amplitude is not None and amplitude < historical_a42_boundary(alpha))
    return bool(root_verified and all(checks.values())), checks


def mode_reference(row):
    src = MODES / str(row.slice_file)
    require(src.is_file(), f"Missing C11 modal slice: {src}")
    with np.load(src, allow_pickle=False) as z:
        require("global_index" in z.files, f"Missing global_index in {src}")
        gi = np.asarray(z["global_index"]).reshape(-1)
        positions = np.flatnonzero(gi == int(row.global_index))
        require(len(positions) == 1, f"Nonunique C11 modal index {row.global_index} in {src}")
        k = int(positions[0])
        metrics = {}
        for key in ("boundary_amplitude", "raw_matching_residual",
                    "raw_odd_center_error", "raw_even_center_error", "center_condition_error"):
            metrics[key] = (safe_float(np.asarray(z[key]).reshape(-1)[k])
                            if key in z.files else None)
        metrics["available_slice_keys"] = sorted(z.files)
    return metrics


def main():
    require(not OUT.exists(), f"Destination already exists: {OUT}; refusing overwrite")
    require(INDEX.is_file(), f"Missing C11 reference index: {INDEX}")
    manifest_path = SRC / "PRECOMMITTED_40_MANIFEST.json"
    sample_path = SRC / "PRECOMMITTED_40_C11_COORDINATES.csv"
    require(manifest_path.is_file() and sample_path.is_file(), "Missing precommitment")
    manifest = json.loads(manifest_path.read_text())
    require(sha_bytes(sample_path.read_bytes()) == manifest["sample_sha256"],
            "V3 coordinate precommitment hash mismatch")
    pts = pd.read_csv(sample_path).set_index("sample_id")
    require(len(pts) == 40 and set(pts.index) == set(range(40)), "Wrong V3 sample")
    ref = pd.read_csv(INDEX)
    require(set(("global_index", "branch", "slice_file", "cr", "ci", "Mach", "alpha")).issubset(ref.columns),
            "C11 reference index schema mismatch")
    inputs = sorted((SRC / "pointwise").glob("C31V3_*.json"))
    require(len(inputs) == 40, f"Expected 40 V3 results, got {len(inputs)}")
    records = []
    hashes = {}
    for path in inputs:
        payload = path.read_bytes()
        hashes[path.relative_to(ROOT).as_posix()] = sha_bytes(payload)
        obj = json.loads(payload)
        br = obj["branch"]
        sid = int(obj["sample_id"])
        require(br in EXPECTED and sid in pts.index, f"Unknown branch or sample: {br}/{sid}")
        s = pts.loc[sid]
        require(str(s.branch) == br and int(s.global_index) == int(obj["global_index"]),
                f"Incorrect point identity at {sid}")
        require(abs(float(s.Mach) - float(obj["Mach"])) < 1e-10
                and abs(float(s.alpha) - float(obj["alpha"])) < 1e-10,
                f"Point coordinates differ at {sid}")
        require(obj["point_manifest_sha256"] == manifest["sample_sha256"],
                f"Point {sid} precommitment inconsistent")
        require(obj["checkpoint_sha256"] == EXPECTED[br], f"Checkpoint mismatch {sid}")
        q = ref.loc[(ref.branch == br) & (ref.global_index == int(s.global_index))]
        require(len(q) == 1, f"Nonunique C11 record for {sid}")
        r = q.iloc[0]
        require(abs(float(r.Mach)-float(s.Mach)) < 1e-10
                and abs(float(r.alpha)-float(s.alpha)) < 1e-10,
                f"Reference geometry mismatch {sid}")
        d = mode_reference(r)
        trials = obj["methods"]["PINN_seeded"]["trials"]
        require(len(trials) >= 1, f"No PINN-seeded attempt for {sid}")
        first = trials[0]
        qcs = first.get("qc") or {}
        canon = (first.get("modal_diagnostics") or {}).get("canonical") or {}
        match = (first.get("modal_diagnostics") or {}).get("match") or {}
        amp = safe_float(canon.get("boundary_amplitude"))
        mismatch = safe_float(match.get("complex_gamma_mismatch_at_match"))
        cr = safe_float(first.get("cr")); ci = safe_float(first.get("ci"))
        diff = abs(complex(cr,ci)-complex(float(r.cr),float(r.ci))) if cr is not None and ci is not None else None
        res = safe_float(first.get("root_residual")); ind = safe_float(first.get("independent_residual"))
        root_verified = bool(res is not None and res < 1e-8 and ind is not None and ind < 1e-6
                             and ci is not None and ci > 0)
        original_pass = bool(first.get("success", False))
        replay_pass = None
        if br == "A":
            # Replay is explicitly limited to A; official A42 boundary policy.
            require(qcs and amp is not None, f"A first attempt lacks modal QC at {sid}")
            replay_pass, _ = qc_replay_A(qcs,float(s.alpha),amp,root_verified)
        failed = [k for k,v in qcs.items() if v is False]
        records.append({
            "sample_id":sid,"branch":br,"region":str(s.region),"global_index":int(s.global_index),
            "Mach":float(s.Mach),"alpha":float(s.alpha),
            "first_reason":first.get("reason"),"first_V3_pass":original_pass,
            "A42_boundary_replay_pass":replay_pass,
            "root_numeric_prechecks":root_verified,
            "first_qc_failed":",".join(failed),
            "candidate_boundary":amp,"C31_boundary_limit":0.01,
            "A42_boundary_limit_diagnostic":historical_a42_boundary(float(s.alpha)),
            "C11_boundary":d["boundary_amplitude"],
            "candidate_matching":mismatch,"C31_matching_limit":1e-7,
            "C11_matching":d["raw_matching_residual"],
            "C11_odd_center_error":d["raw_odd_center_error"],
            "C11_even_center_error":d["raw_even_center_error"],
            "candidate_independent_residual":ind,
            "candidate_root_residual":res,
            "abs_spectral_discrepancy_for_diagnostic_only":diff,
            "C11_slice_diagnostics_present":bool(d["boundary_amplitude"] is not None
                                                 and d["raw_matching_residual"] is not None),
        })
    frame = pd.DataFrame(records).sort_values("sample_id").reset_index(drop=True)
    require(list(frame.sample_id) == list(range(40)), "Missing or duplicate IDs")
    A = frame[frame.branch == "A"]
    B = frame[frame.branch == "B"]
    require(len(A) == len(B) == 20, "Wrong branch split")
    require(A.C11_slice_diagnostics_present.all() and B.C11_slice_diagnostics_present.all(),
            "Historical modal baseline missing in at least one slice: inspect before accepting conclusions")
    a_original = int(A.first_V3_pass.sum())
    a_replay = int(A.A42_boundary_replay_pass.sum())
    b_original = int(B.first_V3_pass.sum())
    summary = {
        "status":"READ_ONLY_QC_REPLAY_COMPLETE",
        "source":"C31_pilot20_v3; first PINN-seeded root only",
        "precommitted_sha256":manifest["sample_sha256"],
        "checkpoint_expected_sha256":EXPECTED,
        "v3_input_sha256":hashes,
        "branch_A":{
            "n":20,"first_V3_pass":a_original,
            "first_replay_with_official_A42_boundary":a_replay,
            "replayed_newly_accepted_ids":list(A.loc[~A.first_V3_pass & A.A42_boundary_replay_pass,"sample_id"].astype(int)),
            "boundary_formula":"max(0.01,1.3*exp(-10*alpha))",
            "method":"posthoc replay of existing measured QC, not a new solver run",
        },
        "branch_B":{
            "n":20,"first_V3_pass":b_original,
            "reclassified_pass":None,
            "B_QC_POLICY":"UNCHANGED; do not assign a new boundary/matching threshold without physical numerical audit",
            "rejected_boundary_only_ids":list(B.loc[B.first_qc_failed=="boundary","sample_id"].astype(int)),
            "rejected_with_matching_ids":list(B.loc[B.first_qc_failed.str.contains("matching"),"sample_id"].astype(int)),
            "C11_reference_violate_C31_boundary_count":int((B.C11_boundary>=0.01).sum()),
            "C11_reference_violate_C31_matching_count":int((B.C11_matching>=1e-7).sum()),
            "C11_reference_max_boundary":float(B.C11_boundary.max()),
            "C11_reference_max_matching":float(B.C11_matching.max()),
        },
        "limitations":"C11 spectral closeness is diagnostic only; never used for a timed success or seed. C11 reference mode QC is an empirical baseline, not proof of strict finite-domain physical BC."
    }
    # Only independent new files in a new directory; no existing source/results touched.
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"C31_QC_REPLAY_POINTWISE_v4.csv").open("x",encoding="utf-8") as f:
        frame.to_csv(f,index=False,float_format="%.16g")
    with (OUT/"C31_QC_REPLAY_SUMMARY_v4.json").open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2,allow_nan=False);f.write("\n")
    print("C31_QC_REPLAY_V4: COMPLETE", flush=True)
    print("A: original",a_original,"/20; A42 frozen boundary replay",a_replay,"/20",flush=True)
    print("B: original",b_original,"/20; NO B policy changed",flush=True)
    print("B C11 modes violating C31 boundary limit:",summary["branch_B"]["C11_reference_violate_C31_boundary_count"],"/20")
    print("B C11 modes violating C31 matching limit:",summary["branch_B"]["C11_reference_violate_C31_matching_count"],"/20")
    print("B boundary-only rejected IDs:",summary["branch_B"]["rejected_boundary_only_ids"])
    print("B matching rejected IDs:",summary["branch_B"]["rejected_with_matching_ids"])
    print("\n=== B: C11 reference vs candidate ===")
    print(B[["sample_id","alpha","first_qc_failed","C11_boundary","candidate_boundary",
             "C11_matching","candidate_matching","abs_spectral_discrepancy_for_diagnostic_only"]].to_string(index=False,
             float_format=lambda x:f"{x:.6g}"))
    print("\nOUTPUT:",OUT)

if __name__ == "__main__":
    main()
