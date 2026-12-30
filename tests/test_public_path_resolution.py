#!/usr/bin/env python3
"""Regression tests for the explicit historical-to-public path registry."""
from __future__ import annotations

import hashlib
import json
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("public_paths", ROOT / "code/portable/public_paths.py")
public_paths = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(public_paths)

rules = public_paths.load_registry(ROOT)
assert len(rules) == 6
for rule in rules:
    old = rule["historical_prefix"]
    expected = (ROOT / rule["public_prefix"]).resolve()
    assert Path(public_paths.relocate_string(old, ROOT)) == expected
    assert Path(public_paths.relocate_string(old + "/child.dat", ROOT)) == expected / "child.dat"
    assert public_paths.relocate_string("prefix" + old + "/child.dat", ROOT) == "prefix" + old + "/child.dat"
    assert public_paths.resolve_public_path(rule["public_prefix"], ROOT) == expected

try:
    public_paths.resolve_public_path("/lustre/fswork/projects/rech/fdb/usv13rn/UNKNOWN/file", ROOT)
except ValueError:
    pass
else:
    raise AssertionError("unknown historical roots must fail in strict resolution")

sample = {"paths": [rules[0]["historical_prefix"] + "/x", {"nested": rules[1]["historical_prefix"] + "/y"}], "n": 3}
mapped = public_paths.relocate_json(sample, ROOT, strict=True)
assert mapped["n"] == 3
assert mapped["paths"][0] == str((ROOT / rules[0]["public_prefix"]).resolve()) + "/x"
assert mapped["paths"][1]["nested"] == str((ROOT / rules[1]["public_prefix"]).resolve()) + "/y"

hashes = {
    "DIAGNOSTICS.jsonl": "8304e7f6cdfef1d42d28e3464b99c013306d06c79d14c1cd624d89f170ce6a58",
    "MODES_A_1000.npz": "b88744c72ed013eec4ad1ca9b232d935d268211817ee49274820ea40122471fa",
    "MODES_B_1000.npz": "3a7034b97f5e735a509763cf69d19cd5503c68c70cd81ecbc90b44ac124fa39c",
    "REVIEW.csv": "628a5f8c9aad1972258451479e458d1b2d51abcebe69ba3268c806a20844cc18",
    "SPECTRUM_CERTIFIED.csv": "5bacbebefb0d61f01623245e24d0accba440282e077e89d852464458e70de94b",
    "SUMMARY.csv": "631824bdf17bd09d1f1616c1efc645a085cdbf30e6a34901e2243918c4106249",
}
ref = ROOT / "results/classical_references/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL"
for name, expected in hashes.items():
    h = hashlib.sha256((ref / name).read_bytes()).hexdigest()
    assert h == expected, (name, h, expected)
print("PUBLIC_PATH_RESOLUTION_PASS")
