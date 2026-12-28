#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import json
import py_compile
import shutil
import subprocess

import pandas as pd

ROOT = Path.cwd()
CODE = ROOT / "code/scripts/learning"
HPC = ROOT / "code/scripts/hpc"
MODEL_DIR = ROOT / "code/models"
RESULTS = ROOT / "results/learning/global_pinn"

TAG = "C24A_B28_spbeta10_v1"
OLD_TAG = "C23B_wcr06_wneg0100_v1"

DATA = ROOT / "assets/anchors" / TAG
OUT = RESULTS / f"{TAG}_sweep"

MODEL_OLD = MODEL_DIR / "global_kh_pinn.py"
MODEL_NEW = MODEL_DIR / "global_kh_pinn_c24a_v1.py"

TRAIN_OLD = CODE / "c23b_wcr06_wneg0100_train_v1.py"
IMPL_OLD = CODE / "c23b_wcr06_wneg0100_audit_impl_v1.py"
CLI_OLD = CODE / "c23b_wcr06_wneg0100_audit_cli_v1.py"

TRAIN_NEW = CODE / "c24a_train_v1.py"
IMPL_NEW = CODE / "c24a_audit_impl_v1.py"
CLI_NEW = CODE / "c24a_audit_cli_v1.py"

for d in (DATA, OUT, HPC, ROOT / "results/logs"):
    d.mkdir(parents=True, exist_ok=True)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_write(path, content):
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(
                f"Refusing overwrite: {path}"
            )
    else:
        path.write_text(content)


def safe_copy(src, dst):
    if not src.is_file():
        raise FileNotFoundError(src)

    if dst.exists():
        if sha256(src) != sha256(dst):
            raise RuntimeError(
                f"Existing C24 file differs: {dst}"
            )
    else:
        shutil.copy2(src, dst)


print("========== CHECK FROZEN SOURCES ==========")

sources = [
    MODEL_OLD, TRAIN_OLD, IMPL_OLD, CLI_OLD
]

for p in sources:
    if not p.is_file():
        raise FileNotFoundError(p)
    print(p, sha256(p))

# -------------------------------------------------
# 1. B28 DATASETS
# -------------------------------------------------

print("\n========== B28 DATASETS ==========")

dataset_names = [
    "C12D_ANCHORS_B_N028.csv",
    "C12D_EVAL_B_N028.csv",
]

for name in dataset_names:
    source = (
        ROOT / "assets/anchors/C23B_weight_v1" / name
    )
    safe_copy(source, DATA / name)

anchors = pd.read_csv(DATA / dataset_names[0])
evals = pd.read_csv(DATA / dataset_names[1])

assert len(anchors) == 28
assert len(evals) == 5375
assert anchors.global_index.is_unique
assert evals.global_index.is_unique
assert set(anchors.global_index).isdisjoint(
    set(evals.global_index)
)

print("B28 DATASET: PASS")

# -------------------------------------------------
# 2. VERSIONED POSITIVE-CI MODEL
# -------------------------------------------------

print("\n========== MODEL SOFTPLUS ==========")

source = MODEL_OLD.read_text()
tree = ast.parse(source)

classes = [
    n for n in tree.body
    if isinstance(n, ast.ClassDef)
    and n.name == "GlobalKHPINN"
]

if len(classes) != 1:
    raise RuntimeError(
        "Expected one GlobalKHPINN class"
    )

methods = [
    n for n in classes[0].body
    if isinstance(n, ast.FunctionDef)
    and n.name == "eigenvalue"
]

if len(methods) != 1:
    raise RuntimeError(
        "Expected one eigenvalue method"
    )

method = methods[0]

ci_assignments = [
    n for n in method.body
    if isinstance(n, ast.Assign)
    and len(n.targets) == 1
    and isinstance(n.targets[0], ast.Name)
    and n.targets[0].id == "ci"
]

if len(ci_assignments) != 1:
    raise RuntimeError(
        "Cannot safely identify ci assignment"
    )

target = ci_assignments[0]

if ast.unparse(target.value) != "out[..., 1:2]":
    raise RuntimeError(
        "Unexpected ci computation: "
        + ast.unparse(target.value)
    )

if target.lineno != target.end_lineno:
    raise RuntimeError(
        "Unexpected multiline ci assignment"
    )

lines = source.splitlines(keepends=True)
line = lines[target.lineno - 1]
indent = line[:len(line) - len(line.lstrip())]

injection = (
    indent
    + "# C24-A: enforce ci > 0 by construction.\n"
    + indent
    + "ci = torch.nn.functional.softplus("
      "ci, beta=10.0)\n"
)

lines.insert(target.end_lineno, injection)

model_text = "".join(lines)
ast.parse(model_text)

assert model_text.count(
    "torch.nn.functional.softplus(ci, beta=10.0)"
) == 1

safe_write(MODEL_NEW, model_text)

print("MODEL SOFTPLUS: PASS")

# -------------------------------------------------
# 3. VERSIONED TRAINER AND AUDITORS
# -------------------------------------------------

print("\n========== TRAINER + AUDITOR ==========")

OLD_MODULE = "code.models.global_kh_pinn"
NEW_MODULE = "code.models.global_kh_pinn_c24a_v1"

old_train = TRAIN_OLD.read_text()
old_impl = IMPL_OLD.read_text()
old_cli = CLI_OLD.read_text()

if OLD_TAG not in old_train:
    raise RuntimeError(
        "C23 trainer output path not found"
    )

if OLD_MODULE not in old_train:
    raise RuntimeError(
        "C23 trainer model import not found"
    )

if OLD_MODULE not in old_cli:
    raise RuntimeError(
        "C23 audit model import not found"
    )

train = (
    old_train
    .replace(OLD_TAG, TAG)
    .replace(
        "assets/anchors/C23B_weight_v1",
        f"assets/anchors/{TAG}"
    )
    .replace(OLD_MODULE, NEW_MODULE)
)

impl = (
    old_impl
    .replace(OLD_TAG, TAG)
    .replace(OLD_MODULE, NEW_MODULE)
)

cli = (
    old_cli
    .replace(OLD_TAG, TAG)
    .replace(OLD_MODULE, NEW_MODULE)
    .replace(
        "c23b_wcr06_wneg0100_audit_impl_v1",
        "c24a_audit_impl_v1"
    )
)

if "assets/anchors/" + TAG not in train:
    raise RuntimeError("C24 dataset path missing")

if NEW_MODULE not in train or NEW_MODULE not in cli:
    raise RuntimeError("C24 model import missing")

def uses_old_model_import(content):
    tree = ast.parse(content)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == OLD_MODULE:
                return True

        if isinstance(node, ast.Import):
            if any(
                alias.name == OLD_MODULE
                for alias in node.names
            ):
                return True

    return False


if any(
    uses_old_model_import(content)
    for content in (train, cli, impl)
):
    raise RuntimeError(
        "An old model import remains in C24"
    )

if (
    'weights["cr_anchor"] = 6.0' not in train
    or 'weights["ci_negative"] = 100.0' not in train
):
    raise RuntimeError(
        "Expected frozen C23 weights missing"
    )

for path, content in (
    (TRAIN_NEW, train),
    (IMPL_NEW, impl),
    (CLI_NEW, cli),
):
    safe_write(path, content)

for p in (
    MODEL_NEW,
    TRAIN_NEW,
    IMPL_NEW,
    CLI_NEW,
):
    py_compile.compile(str(p), doraise=True)

print("C24 TRAINER + AUDITOR: PASS")

# -------------------------------------------------
# 4. TRAINING WRAPPER
# -------------------------------------------------

wrapper = r'''#!/usr/bin/env python3

from pathlib import Path
import argparse
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--steps", type=int, default=10000)
args = parser.parse_args()

original = argparse._ActionsContainer.add_argument

def patched(self, *names, **kwargs):
    if "--budget" in names:
        kwargs["choices"] = [28]
    return original(self, *names, **kwargs)

argparse._ActionsContainer.add_argument = patched

target = (
    ROOT / "code/scripts/learning/c24a_train_v1.py"
)

sys.path.insert(0, str(ROOT))

sys.argv = [
    str(target),
    "--branch", "B",
    "--budget", "28",
    "--seed", str(args.seed),
    "--steps", str(args.steps),
]

print("C24A TRAINER:", target)
print("SEED:", args.seed)
print("STEPS:", args.steps)

runpy.run_path(str(target), run_name="__main__")
'''

safe_write(
    CODE / "c24a_train_cli_v1.py",
    wrapper
)

# -------------------------------------------------
# 5. SLURM SMOKE
# -------------------------------------------------

smoke = r'''#!/bin/bash
#SBATCH --job-name=C24A_SMK
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/C24A_SMOKE_%j.out
#SBATCH --error=results/logs/C24A_SMOKE_%j.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SEED=987659
STEPS=1

python code/scripts/learning/c24a_train_cli_v1.py \
  --seed "$SEED" \
  --steps "$STEPS"

RUN="B_N028_seed${SEED}_steps${STEPS}"
TAG="C24A_B28_spbeta10_v1"

TRAIN="results/learning/global_pinn/${TAG}_train"
AUDIT="results/learning/global_pinn/${TAG}_audit"

test -s "$TRAIN/$RUN/checkpoint.pt"

python code/scripts/learning/c24a_audit_cli_v1.py \
  --branch B \
  --budget 28 \
  --seed "$SEED" \
  --steps "$STEPS"

python - "$AUDIT/$RUN/pointwise.csv" <<'PY'
import sys
import numpy as np
import pandas as pd

x = pd.read_csv(sys.argv[1])

assert len(x) == 5403
assert x.global_index.is_unique
assert np.isfinite(x.ci_pred).all()

minimum = float(x.ci_pred.min())
n_negative = int((x.ci_pred <= 0).sum())

print("ci_min =", minimum)
print("nonpositive_ci =", n_negative)

assert minimum > 0
assert n_negative == 0

print("C24A POSITIVITY SMOKE: PASS")
PY

echo "C24A SMOKE PASS"
'''

safe_write(
    HPC / "C24A_SMOKE_v1.slurm",
    smoke
)

# -------------------------------------------------
# 6. SLURM MAIN — THREE SEEDS
# -------------------------------------------------

main = r'''#!/bin/bash
#SBATCH --job-name=C24A_SP
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --array=0-2%3
#SBATCH --output=results/logs/C24A_SP_%A_%a.out
#SBATCH --error=results/logs/C24A_SP_%A_%a.err

set -euo pipefail

cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SEEDS=(12345 23456 34567)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

STEPS=10000
TAG="C24A_B28_spbeta10_v1"

RUN="B_N028_seed${SEED}_steps${STEPS}"
TRAIN="results/learning/global_pinn/${TAG}_train"
AUDIT="results/learning/global_pinn/${TAG}_audit"

echo "C24A B28 Softplus beta=10 seed=$SEED"

python code/scripts/learning/c24a_train_cli_v1.py \
  --seed "$SEED" \
  --steps "$STEPS"

test -s "$TRAIN/$RUN/checkpoint.pt"

python code/scripts/learning/c24a_audit_cli_v1.py \
  --branch B \
  --budget 28 \
  --seed "$SEED" \
  --steps "$STEPS"

python - "$AUDIT/$RUN/pointwise.csv" <<'PY'
import sys
import numpy as np
import pandas as pd

x = pd.read_csv(sys.argv[1])

assert len(x) == 5403
assert x.global_index.is_unique

cols = [
    "cr_ref", "ci_ref", "cr_pred", "ci_pred",
    "p_rel_l2", "overlap"
]

assert np.isfinite(x[cols].to_numpy()).all()

minimum = float(x.ci_pred.min())
assert minimum > 0, minimum

print("FULL DOMAIN: 5403 PASS")
print("STRICT POSITIVITY: PASS")
print("MINIMUM ci =", minimum)
PY

echo "C24A RUN PASS: seed=$SEED"
'''

safe_write(
    HPC / "C24A_MAIN_v1.slurm",
    main
)

# -------------------------------------------------
# 7. MANIFEST + SLURM SUBMISSION
# -------------------------------------------------

manifest = {
    "experiment": TAG,
    "branch": "B",
    "anchor_budget": 28,
    "seeds": [12345, 23456, 34567],
    "steps": 10000,
    "ci_transform": "softplus",
    "softplus_beta": 10.0,
    "w_cr": 6,
    "w_ci": 6,
    "w_pde": 100,
    "w_robin": 3,
    "w_mode": 0.6,
    "w_negative": 100,
    "frozen_source_hashes": {
        str(p.relative_to(ROOT)): sha256(p)
        for p in sources
    },
    "new_model_sha256": sha256(MODEL_NEW),
}

safe_write(
    OUT / "C24A_MANIFEST.json",
    json.dumps(manifest, indent=2) + "\n"
)

print("\nC24A PREPARATION: PASS")

ids = OUT / "C24A_JOB_IDS.env"
partial = OUT / "C24A_PARTIAL_SUBMISSION.txt"

if ids.exists():
    print("ALREADY SUBMITTED:")
    print(ids.read_text())
    raise SystemExit(0)

if partial.exists():
    raise RuntimeError(
        f"Partial submission exists: {partial}"
    )

def submit(arguments):
    r = subprocess.run(
        ["sbatch", "--parsable", *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    job = r.stdout.strip().split(";")[0]
    if not job.isdigit():
        raise RuntimeError(r.stdout)
    return job

smoke_id = submit([
    str(HPC / "C24A_SMOKE_v1.slurm")
])

partial.write_text(
    f"SMOKE={smoke_id}\n"
)

main_id = submit([
    f"--dependency=afterok:{smoke_id}",
    str(HPC / "C24A_MAIN_v1.slurm")
])

ids.write_text(
    f"C24A_SMOKE_JOBID={smoke_id}\n"
    f"C24A_MAIN_JOBID={main_id}\n"
)

partial.unlink()

print("\n========== C24A SUBMITTED ==========")
print("SMOKE:", smoke_id)
print("MAIN: ", main_id)
print("THREE GPU RUNS, DEPENDENT ON SMOKE")
