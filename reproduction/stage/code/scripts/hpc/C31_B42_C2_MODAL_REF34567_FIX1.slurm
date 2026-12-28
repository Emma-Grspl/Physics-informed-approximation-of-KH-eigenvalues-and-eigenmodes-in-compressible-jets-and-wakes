#!/bin/bash
#SBATCH --job-name=B42_MODAL_REF_FIX1
#SBATCH --partition=gpu_p13
#SBATCH --account=fdb@v100
#SBATCH --constraint=v100-32g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=results/learning/global_pinn/C31_B42_C2_MODAL_REFINEMENT_V1/logs/%x_%j.out
#SBATCH --error=results/learning/global_pinn/C31_B42_C2_MODAL_REFINEMENT_V1/logs/%x_%j.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

RUN="results/learning/global_pinn/C31_B42_C2_MODAL_REFINEMENT_V1"

sha256sum -c "$RUN/logs/SOURCES_REF34567_FIX1.sha256"

python -B "$RUN/seed34567/evaluate_ref2000_fix1.py"

python -B - <<'PY'
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

D = Path(
    "results/learning/global_pinn/"
    "C31_B42_C2_MODAL_REFINEMENT_V1/seed34567"
)

OLD = Path(
    "results/analysis/"
    "C31_B42_C2_DIRECT_REF2000_V2/RESULTS"
)

RES = D / "REF2000/RESULTS"

def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

m = read(D / "RUN_MANIFEST.json")
best = m["selected"]

sp = D / "REF2000/CANDIDATE_SELECTION.json"
s = read(sp)

summary_path = RES / "RUN_SUMMARY.json"
summary = read(summary_path)

assert summary["status"] == "DIRECT_EVALUATION_COMPLETE"
assert summary["historical_B34_replay_pass"] is True
assert summary["trainer_updates"] == 0
assert summary["new_classical_calculations"] == 0
assert summary["checkpoint_sha256"] == best["checkpoint_sha256"]
assert summary["selection_sha256"] == sha(sp)
assert summary["supervision"] == m["supervision"]

for name, digest in summary["artifacts_sha256"].items():
    assert sha(RES / name) == digest

a = pd.read_csv(OLD / "POINTWISE_B_2000.csv")
b = pd.read_csv(RES / "POINTWISE_B_2000.csv")

assert len(a) == len(b) == 2000

for col in (
    "sample_id", "expert",
    "spectral_pass", "positive_pass",
):

    assert np.array_equal(a[col], b[col])

for col in (
    "Mach", "alpha",
    "cr_ref", "ci_ref",
    "cr_pred", "ci_pred",
):

    assert np.allclose(
        a[col], b[col],
        rtol=0, atol=1e-12
    )

    print(
        "SPECTRAL_REPLAY", col,
        "MAX_DELTA",
        np.abs(a[col]-b[col]).max()
    )

print("FROZEN_SPECTRUM_REF2000_PASS", 34567)

count = int(b.joint_positive_pass.sum())

assert count == summary["overall"]["joint_positive_pass"]

record = {
    "status": "MODAL_REFINEMENT_REF2000_COMPLETE",
    "seed": 34567,
    "selected_checkpoint_sha256": best["checkpoint_sha256"],
    "selected_block": best["block"],
    "joint_positive_count": count,
    "strict_99_pass": count >= 1981,
    "physics_gate_pass": best["physics_gate_pass"],
    "spectral_weights_frozen": True,
    "reference_summary_sha256": sha(summary_path),
    "evaluator_sha256": sha(D / "evaluate_ref2000_fix1.py"),
    "recovery": "ROOT_PATH_FIX_ONLY",
}

with (D / "FINAL_MANIFEST.json").open("x") as f:

    json.dump(record, f, indent=2)
    f.write("\n")

print(
    "MODAL_GAINED",
    int((b.modal_pass & ~a.modal_pass).sum())
)

print(
    "MODAL_LOST",
    int((~b.modal_pass & a.modal_pass).sum())
)

print(
    "C2_MODAL_COMPLETE",
    34567,
    count, "/2000",
    "PHYSICS_GATE", best["physics_gate_pass"]
)

print("NO_TRAINING_PERFORMED")

PY

