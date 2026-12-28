#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import json
import py_compile
import subprocess
import sys

import pandas as pd

ROOT = Path.cwd()
CODE = ROOT / "code/scripts/learning"
HPC = ROOT / "code/scripts/hpc"
RES = ROOT / "results/learning/global_pinn"

TAG = "C24B_B34_targeted_v1"
OLD = "C23B_wcr06_wneg0100_v1"

DATA = ROOT / "assets/anchors" / TAG
OUT = RES / (TAG + "_sweep")

for p in (DATA, OUT, HPC, ROOT / "results/logs"):
    p.mkdir(parents=True, exist_ok=True)

SEEDS = (12345, 23456, 34567)
STEPS = 10000
NEW_IDS = (9124, 9157, 4530, 4537, 8716, 8747)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_write(path, content):
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(
                f"Refusing to overwrite different file: {path}"
            )
    else:
        path.write_text(content)


def save_csv(path, frame):
    safe_write(path, frame.to_csv(index=False))


print("========== FROZEN C23 SOURCES ==========")

train_src = CODE / "c23b_wcr06_wneg0100_train_v1.py"
impl_src = CODE / "c23b_wcr06_wneg0100_audit_impl_v1.py"
cli_src = CODE / "c23b_wcr06_wneg0100_audit_cli_v1.py"

for p in (train_src, impl_src, cli_src):
    if not p.is_file():
        raise FileNotFoundError(p)
    print(p.name, sha(p))


print("\n========== CREATE B34 DATASET ==========")

source_dir = ROOT / "assets/anchors/C23B_weight_v1"

a = pd.read_csv(
    source_dir / "C12D_ANCHORS_B_N028.csv"
)

e = pd.read_csv(
    source_dir / "C12D_EVAL_B_N028.csv"
)

if len(a) != 28 or len(e) != 5375:
    raise RuntimeError("Unexpected B28 sizes")

if not a.global_index.is_unique:
    raise RuntimeError("Duplicate B28 anchors")

if not e.global_index.is_unique:
    raise RuntimeError("Duplicate B28 evaluations")

a_ids = set(a.global_index.astype(int))
e_ids = set(e.global_index.astype(int))

if a_ids & e_ids:
    raise RuntimeError("B28 anchor/eval overlap")

if not set(NEW_IDS).issubset(e_ids):
    raise RuntimeError("Some candidates missing from B28 eval")

if set(NEW_IDS) & a_ids:
    raise RuntimeError("Some candidates already supervised")

required = [
    "global_index", "Mach", "alpha",
    "cr_ref", "ci_ref",
    "modal_slice_file",
    "modal_row_in_slice",
    "modal_source",
]

for column in required:
    if column not in a or column not in e:
        raise RuntimeError(
            f"Missing required column: {column}"
        )

extra = (
    e.set_index("global_index")
    .loc[list(NEW_IDS)]
    .reset_index()
)

if extra[required].isna().any().any():
    raise RuntimeError(
        "Incomplete spectral/modal metadata"
    )

# Preserve all original B28 anchor columns.
# Missing optional selection metadata stays missing;
# it is not fabricated.
added = extra.reindex(columns=a.columns)

if "anchor_order" in added.columns:
    added["anchor_order"] = range(29, 35)

if "selection_reason" in added.columns:
    added["selection_reason"] = (
        "C24B_targeted_spectral_error"
    )

b34 = pd.concat(
    [a, added],
    ignore_index=True
)

eval34 = e.loc[
    ~e.global_index.isin(NEW_IDS)
].copy()

if len(b34) != 34 or len(eval34) != 5369:
    raise RuntimeError("B34 cardinality failed")

if not b34.global_index.is_unique:
    raise RuntimeError("Duplicate B34 anchors")

if not eval34.global_index.is_unique:
    raise RuntimeError("Duplicate B34 eval")

if set(b34.global_index) & set(eval34.global_index):
    raise RuntimeError("B34 train/eval leakage")

original_ids = a_ids | e_ids
new_ids = (
    set(b34.global_index.astype(int))
    | set(eval34.global_index.astype(int))
)

if original_ids != new_ids or len(new_ids) != 5403:
    raise RuntimeError("B34 domain mismatch")

# Verify all classical values were preserved exactly.
cols = [
    "global_index", "Mach", "alpha",
    "cr_ref", "ci_ref",
    "modal_slice_file", "modal_row_in_slice",
]

before = pd.concat(
    [a[cols], e[cols]],
    ignore_index=True
).sort_values("global_index").reset_index(drop=True)

after = pd.concat(
    [b34[cols], eval34[cols]],
    ignore_index=True
).sort_values("global_index").reset_index(drop=True)

pd.testing.assert_frame_equal(
    before,
    after,
    check_dtype=False,
)

save_csv(
    DATA / "C12D_ANCHORS_B_N034.csv",
    b34
)

save_csv(
    DATA / "C12D_EVAL_B_N034.csv",
    eval34
)

print("B34 ANCHORS: 34 PASS")
print("B34 EVAL: 5369 PASS")
print("DOMAIN: 5403 PASS")
print("SIX NEW REFERENCES: PASS")


print("\n========== VERSIONED TRAINER AND AUDITOR ==========")

train = train_src.read_text()
impl = impl_src.read_text()
cli = cli_src.read_text()

if OLD not in train:
    raise RuntimeError(
        "C23 output prefix not found in trainer"
    )

if "assets/anchors/C23B_weight_v1" not in train:
    raise RuntimeError(
        "C23 dataset path not found in trainer"
    )

train = (
    train.replace(OLD, TAG)
    .replace(
        "assets/anchors/C23B_weight_v1",
        "assets/anchors/" + TAG
    )
)

impl = (
    impl.replace(OLD, TAG)
    .replace(
        "assets/anchors/C23B_weight_v1",
        "assets/anchors/" + TAG
    )
)

old_impl_name = "c23b_wcr06_wneg0100_audit_impl_v1"
new_impl_name = "c24b_audit_impl_v1"

if old_impl_name not in cli:
    raise RuntimeError(
        "C23 audit CLI implementation import not found"
    )

cli = (
    cli.replace(OLD, TAG)
    .replace(old_impl_name, new_impl_name)
    .replace(
        "assets/anchors/C23B_weight_v1",
        "assets/anchors/" + TAG
    )
)

for label, content in (
    ("trainer", train),
    ("auditor", impl),
    ("audit CLI", cli),
):
    ast.parse(content)

    if OLD in content:
        raise RuntimeError(
            f"Old C23 result prefix remains in {label}"
        )

    if "assets/anchors/C23B_weight_v1" in content:
        raise RuntimeError(
            f"Old C23 dataset remains in {label}"
        )

# The experiment keeps the original unconstrained
# model, not the C24A Softplus model.
if "code.models.global_kh_pinn_c24a_v1" in (
    train + impl + cli
):
    raise RuntimeError("Unexpected Softplus model import")

if (
    'weights["cr_anchor"] = 6.0' not in train
    or 'weights["ci_negative"] = 100.0' not in train
):
    raise RuntimeError(
        "Frozen C23 loss weights not found"
    )

train_dst = CODE / "c24b_train_v1.py"
impl_dst = CODE / "c24b_audit_impl_v1.py"
cli_dst = CODE / "c24b_audit_cli_v1.py"

for path, content in (
    (train_dst, train),
    (impl_dst, impl),
    (cli_dst, cli),
):
    safe_write(path, content)
    py_compile.compile(str(path), doraise=True)

print("C24B TRAINER: PASS")
print("C24B AUDITOR: PASS")
print("C23 LOSS WEIGHTS RETAINED: PASS")


print("\n========== TRAINING WRAPPER ==========")

wrapper = r'''#!/usr/bin/env python3

from pathlib import Path
import argparse
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True)
p.add_argument("--steps", type=int, default=10000)
args = p.parse_args()

original = argparse._ActionsContainer.add_argument

def patched(self, *names, **kwargs):
    if "--budget" in names:
        kwargs["choices"] = [34]
    return original(self, *names, **kwargs)

argparse._ActionsContainer.add_argument = patched

target = ROOT / "code/scripts/learning/c24b_train_v1.py"

sys.path.insert(0, str(ROOT))

sys.argv = [
    str(target),
    "--branch", "B",
    "--budget", "34",
    "--seed", str(args.seed),
    "--steps", str(args.steps),
]

runpy.run_path(str(target), run_name="__main__")
'''

wrapper_path = CODE / "c24b_train_cli_v1.py"
safe_write(wrapper_path, wrapper)

py_compile.compile(str(wrapper_path), doraise=True)


print("\n========== SLURM SMOKE ==========")

smoke = r'''#!/bin/bash
#SBATCH --job-name=C24B_SMK
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/C24B_SMOKE_%j.out
#SBATCH --error=results/logs/C24B_SMOKE_%j.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SEED=987663
STEPS=1
TAG="C24B_B34_targeted_v1"
RUN="B_N034_seed${SEED}_steps${STEPS}"

python code/scripts/learning/c24b_train_cli_v1.py \
    --seed "$SEED" \
    --steps "$STEPS"

CKPT="results/learning/global_pinn/${TAG}_train/${RUN}/checkpoint.pt"

test -s "$CKPT"

python code/scripts/learning/c24b_audit_cli_v1.py \
    --branch B \
    --budget 34 \
    --seed "$SEED" \
    --steps "$STEPS"

CSV="results/learning/global_pinn/${TAG}_audit/${RUN}/pointwise.csv"

python - "$CSV" <<'PY'
from pathlib import Path
import sys
import numpy as np
import pandas as pd

p = Path(sys.argv[1])
assert p.is_file()

x = pd.read_csv(p)

assert len(x) == 5403
assert x.global_index.is_unique

cols = [
    "cr_pred", "ci_pred",
    "p_rel_l2", "overlap"
]

assert np.isfinite(x[cols].to_numpy()).all()

print("C24B SMOKE AUDIT 5403: PASS")
PY

echo "C24B SMOKE PASS"
'''

smoke_path = HPC / "C24B_SMOKE_v1.slurm"
safe_write(smoke_path, smoke)


print("\n========== SLURM MAIN ==========")

main = r'''#!/bin/bash
#SBATCH --job-name=C24B_B34
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --array=0-2%3
#SBATCH --output=results/logs/C24B_MAIN_%A_%a.out
#SBATCH --error=results/logs/C24B_MAIN_%A_%a.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SEEDS=(12345 23456 34567)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

STEPS=10000
TAG="C24B_B34_targeted_v1"
RUN="B_N034_seed${SEED}_steps${STEPS}"

echo "C24B B34 seed=$SEED"

python code/scripts/learning/c24b_train_cli_v1.py \
    --seed "$SEED" \
    --steps "$STEPS"

CKPT="results/learning/global_pinn/${TAG}_train/${RUN}/checkpoint.pt"

test -s "$CKPT"

python code/scripts/learning/c24b_audit_cli_v1.py \
    --branch B \
    --budget 34 \
    --seed "$SEED" \
    --steps "$STEPS"

CSV="results/learning/global_pinn/${TAG}_audit/${RUN}/pointwise.csv"

python - "$CSV" <<'PY'
from pathlib import Path
import sys
import numpy as np
import pandas as pd

p = Path(sys.argv[1])
assert p.is_file()

x = pd.read_csv(p)

assert len(x) == 5403
assert x.global_index.is_unique

cols = [
    "cr_pred", "ci_pred",
    "p_rel_l2", "overlap"
]

assert np.isfinite(x[cols].to_numpy()).all()

print("C24B FULL DOMAIN: 5403 PASS")
PY

echo "C24B RUN PASS: seed=$SEED"
'''

main_path = HPC / "C24B_MAIN_v1.slurm"
safe_write(main_path, main)


print("\n========== SAFETY + MANIFEST ==========")

for seed in SEEDS:
    run = f"B_N034_seed{seed}_steps{STEPS}"

    for suffix in ("train", "audit"):
        p = RES / f"{TAG}_{suffix}" / run

        if p.exists():
            raise RuntimeError(
                "Existing C24B results: " + str(p)
            )

manifest = {
    "experiment": TAG,
    "branch": "B",
    "budget": 34,
    "base_budget": 28,
    "new_anchor_indices": list(NEW_IDS),
    "steps": STEPS,
    "seeds": list(SEEDS),
    "w_cr": 6,
    "w_ci": 6,
    "w_negative": 100,
    "architecture": "code.models.global_kh_pinn",
    "training_reference": "C23B_wcr06_wneg0100_v1",
    "common_holdout_size": 5369,
    "frozen_source_hashes": {
        str(p.relative_to(ROOT)): sha(p)
        for p in (train_src, impl_src, cli_src)
    },
    "dataset_hashes": {
        p.name: sha(p)
        for p in (
            DATA / "C12D_ANCHORS_B_N034.csv",
            DATA / "C12D_EVAL_B_N034.csv",
        )
    },
}

safe_write(
    OUT / "C24B_MANIFEST.json",
    json.dumps(manifest, indent=2) + "\n"
)

print("C24B PREPARATION: PASS")


print("\n========== SUBMISSION ==========")

ids_path = OUT / "C24B_JOB_IDS.env"
partial = OUT / "C24B_PARTIAL_SUBMISSION.txt"

if ids_path.exists():
    print("Already submitted:")
    print(ids_path.read_text())
    sys.exit(0)

if partial.exists():
    raise RuntimeError(
        "Partial submission exists: " + str(partial)
    )


def submit(args):
    r = subprocess.run(
        ["sbatch", "--parsable", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    job = r.stdout.strip().split(";")[0]

    if not job.isdigit():
        raise RuntimeError(r.stdout)

    return job


smoke_id = submit([str(smoke_path)])

partial.write_text(f"SMOKE={smoke_id}\n")

main_id = submit([
    f"--dependency=afterok:{smoke_id}",
    str(main_path),
])

ids_path.write_text(
    f"C24B_SMOKE_JOBID={smoke_id}\n"
    f"C24B_MAIN_JOBID={main_id}\n"
)

partial.unlink()

print("C24B SUBMITTED: PASS")
print("SMOKE:", smoke_id)
print("MAIN:", main_id)
print("THREE B34 RUNS")
