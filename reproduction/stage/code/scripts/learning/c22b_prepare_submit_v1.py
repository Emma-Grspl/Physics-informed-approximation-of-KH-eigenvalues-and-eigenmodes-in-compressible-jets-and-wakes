#!/usr/bin/env python3

import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import py_compile

import pandas as pd

ROOT = Path.cwd()
CODE = ROOT / "code/scripts/learning"
HPC = ROOT / "code/scripts/hpc"
RES = ROOT / "results/learning/global_pinn"
LOGS = ROOT / "results/logs"
DATA = ROOT / "assets/anchors/C22B_weight_v1"
META = RES / "C22B_weight_v1_sweep"

SOURCE_TRAIN = CODE / "c20b_train_B_targeted_v2.py"
SOURCE_AUDIT = CODE / "c20b_v2_audit_impl.py"
SOURCE_AUDIT_CLI = CODE / "c20b_full_domain_audit_v2.py"

WEIGHTS = (3, 6)
BUDGETS = (20, 28)
SEEDS = (12345, 23456, 34567)
STEPS = 10000

for d in (HPC, LOGS, DATA, META):
    d.mkdir(parents=True, exist_ok=True)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def safe_text(path, content):
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(
                f"Existing C22 file differs; refusing overwrite: {path}"
            )
    else:
        path.write_text(content)

def safe_copy(source, destination):
    if not source.is_file():
        raise FileNotFoundError(source)

    if destination.exists():
        if sha256(source) != sha256(destination):
            raise RuntimeError(
                f"Existing C22 dataset differs: {destination}"
            )
    else:
        shutil.copy2(source, destination)

def is_one(node):
    return (
        isinstance(node, ast.Constant)
        and type(node.value) in (int, float)
        and math.isclose(float(node.value), 1.0)
    )

def cr_weight_name(name):
    n = name.lower()
    n = re.sub(r"[^a-z0-9]+", "_", n).strip("_")

    exact = {
        "w_cr", "w_cr_anchor", "w_cr_loss", "w_cr_data",
        "weight_cr", "weight_cr_anchor", "weight_cr_loss",
        "cr_weight", "cr_anchor_weight", "cr_loss_weight",
        "lambda_cr", "lambda_cr_anchor", "lambda_cr_loss",
        "w_spectral_cr", "w_supervision_cr",
    }
    if n in exact:
        return True

    parts = set(n.split("_"))
    return (
        "cr" in parts
        and bool(parts & {"weight", "w", "lambda"})
    )

def patch_cr_weight(source, desired):
    tree = ast.parse(source)
    patches = {}

    def add_constant(node, reason):
        if not is_one(node):
            return
        location = (
            node.lineno,
            node.col_offset,
            node.end_lineno,
            node.end_col_offset,
        )
        patches[location] = reason

    for node in ast.walk(tree):

        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if cr_weight_name(target.id):
                        add_constant(
                            node.value,
                            "assignment:" + target.id
                        )

        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                if cr_weight_name(node.target.id):
                    add_constant(
                        node.value,
                        "assignment:" + node.target.id
                    )

        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (
                    isinstance(key, ast.Constant)
                    and key.value in ("cr_anchor", "w_cr")
                ):
                    add_constant(value, "dictionary:cr_anchor")

        elif isinstance(node, ast.keyword):
            if node.arg in ("cr_anchor", "w_cr"):
                add_constant(node.value, "keyword:cr_anchor")

        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Mult):
                for constant, other in (
                    (node.left, node.right),
                    (node.right, node.left),
                ):
                    if not is_one(constant):
                        continue

                    expr = ast.unparse(other).lower()

                    if (
                        "cr" in expr
                        and any(
                            s in expr
                            for s in ("loss", "anchor", "sup", "mse")
                        )
                    ):
                        add_constant(
                            constant,
                            "objective:" + expr[:70]
                        )

    if not patches:
        print("\n=== SOURCE CR-WEIGHT DIAGNOSTIC ===")
        for line_no, line in enumerate(
            source.splitlines(), 1
        ):
            if (
                "cr_anchor" in line
                or "w_cr" in line
                or "loss_cr" in line
            ):
                print(f"{line_no}: {line}")
        raise RuntimeError(
            "Cannot identify the numerical cr weight safely; "
            "C22 will NOT be submitted."
        )

    lines = source.splitlines(keepends=True)

    for loc, reason in sorted(
        patches.items(), reverse=True
    ):
        lineno, col, endline, endcol = loc

        if lineno != endline:
            raise RuntimeError(
                f"Multiline coefficient not supported: {loc}"
            )

        raw = lines[lineno - 1].encode("utf-8")
        old = raw[col:endcol].decode("utf-8")

        if not math.isclose(float(old), 1.0):
            raise RuntimeError(
                f"Unexpected old coefficient {old!r} at {loc}"
            )

        replacement = str(float(desired)).encode("utf-8")

        raw = (
            raw[:col]
            + replacement
            + raw[endcol:]
        )

        lines[lineno - 1] = raw.decode("utf-8")

    result = "".join(lines)
    ast.parse(result)

    print(f"\nW_CR = {desired}")
    for loc, reason in sorted(patches.items()):
        print(f"  line {loc[0]}: {reason}: 1.0 -> {desired}.0")

    return result

# ----------------------------------------------------------
# 1. INPUT VALIDATION
# ----------------------------------------------------------

print("========== INPUT VALIDATION ==========")

for source in (
    SOURCE_TRAIN,
    SOURCE_AUDIT,
    SOURCE_AUDIT_CLI,
):
    if not source.is_file():
        raise FileNotFoundError(source)

for budget in BUDGETS:
    original_dir = (
        ROOT / "assets/anchors/C18_strict"
        if budget == 20
        else ROOT / "assets/anchors/C20B_targeted_v2"
    )

    files = [
        f"C12D_ANCHORS_B_N{budget:03d}.csv",
        f"C12D_EVAL_B_N{budget:03d}.csv",
    ]

    for filename in files:
        safe_copy(
            original_dir / filename,
            DATA / filename,
        )

    a = pd.read_csv(DATA / files[0])
    e = pd.read_csv(DATA / files[1])

    assert len(a) == budget, budget
    assert len(e) + len(a) == 5403
    assert a.global_index.is_unique
    assert e.global_index.is_unique

    assert set(a.global_index).isdisjoint(
        set(e.global_index)
    )

    print(
        f"B{budget}: "
        f"anchors={len(a)} "
        f"eval={len(e)} "
        f"PASS"
    )

source_text = SOURCE_TRAIN.read_text()

for token in (
    "assets/anchors/C20B_targeted_v2",
    "C20B_targeted_v2_train",
):
    if token not in source_text:
        raise RuntimeError(
            f"Unexpected C20B trainer layout: missing {token}"
        )

# ----------------------------------------------------------
# 2. CLONE TRAINERS AND AUDITORS
# ----------------------------------------------------------

print("\n========== CREATE C22 TRAINERS ==========")

for weight in WEIGHTS:
    tag = f"wcr{weight:02d}"

    trainer_text = source_text.replace(
        "assets/anchors/C20B_targeted_v2",
        "assets/anchors/C22B_weight_v1",
    ).replace(
        "C20B_targeted_v2_train",
        f"C22B_{tag}_v1_train",
    ).replace(
        "C20B_targeted_v2",
        f"C22B_{tag}_v1",
    )

    trainer_text = patch_cr_weight(
        trainer_text,
        weight,
    )

    trainer_path = CODE / f"c22b_{tag}_train_v1.py"

    safe_text(
        trainer_path,
        trainer_text,
    )

    audit_impl_name = f"c22b_{tag}_audit_impl_v1"
    audit_impl_path = CODE / (audit_impl_name + ".py")

    auditor_text = SOURCE_AUDIT.read_text().replace(
        "C20B_targeted_v2_train",
        f"C22B_{tag}_v1_train",
    ).replace(
        "C20B_targeted_v2_audit",
        f"C22B_{tag}_v1_audit",
    ).replace(
        "C20B_targeted_v2",
        f"C22B_{tag}_v1",
    )

    safe_text(
        audit_impl_path,
        auditor_text,
    )

    audit_cli_text = SOURCE_AUDIT_CLI.read_text().replace(
        "c20b_v2_audit_impl",
        audit_impl_name,
    ).replace(
        "C20B_targeted_v2_train",
        f"C22B_{tag}_v1_train",
    ).replace(
        "C20B_targeted_v2_audit",
        f"C22B_{tag}_v1_audit",
    ).replace(
        "C20B_targeted_v2",
        f"C22B_{tag}_v1",
    )

    audit_cli_path = CODE / f"c22b_{tag}_audit_cli_v1.py"

    safe_text(
        audit_cli_path,
        audit_cli_text,
    )

    for path in (
        trainer_path,
        audit_impl_path,
        audit_cli_path,
    ):
        py_compile.compile(
            str(path),
            doraise=True,
        )

    print(
        f"{tag}: trainer and auditor compiled PASS"
    )

# ----------------------------------------------------------
# 3. VERSIONED CLI WRAPPER
# ----------------------------------------------------------

wrapper = r'''#!/usr/bin/env python3
from pathlib import Path
import argparse
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]

parser = argparse.ArgumentParser()
parser.add_argument("--budget", type=int, required=True,
                    choices=[20, 28])
parser.add_argument("--w-cr", type=int, required=True,
                    choices=[3, 6])
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--steps", type=int, default=10000)
args = parser.parse_args()

# The frozen trainer's historical argparse choices remain
# restricted to the original anchor budgets.
original = argparse._ActionsContainer.add_argument

def patched(self, *names, **kwargs):
    if "--budget" in names:
        kwargs["choices"] = [20, 28]
    return original(self, *names, **kwargs)

argparse._ActionsContainer.add_argument = patched

target = (
    ROOT / "code/scripts/learning"
    / f"c22b_wcr{args.w_cr:02d}_train_v1.py"
)

sys.path.insert(0, str(ROOT))
sys.argv = [
    str(target),
    "--branch", "B",
    "--budget", str(args.budget),
    "--seed", str(args.seed),
    "--steps", str(args.steps),
]

print("C22B TRAIN WRAPPER")
print("trainer =", target)
print("w_cr =", args.w_cr)
print("budget =", args.budget)
print("seed =", args.seed)
print("steps =", args.steps)

runpy.run_path(
    str(target),
    run_name="__main__",
)
'''

safe_text(
    CODE / "c22b_train_cli_v1.py",
    wrapper,
)

py_compile.compile(
    str(CODE / "c22b_train_cli_v1.py"),
    doraise=True,
)

# ----------------------------------------------------------
# 4. SLURM SMOKE: TWO WEIGHTS, SAME SEED
# ----------------------------------------------------------

smoke = r'''#!/bin/bash
#SBATCH --job-name=C22B_SMK
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --array=0-1
#SBATCH --output=results/logs/C22B_SMOKE_%A_%a.out
#SBATCH --error=results/logs/C22B_SMOKE_%A_%a.err

set -euo pipefail

ROOT="$WORK/Part_III"
cd "$ROOT"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WEIGHTS=(3 6)
WCR=${WEIGHTS[$SLURM_ARRAY_TASK_ID]}

printf -v TAG "wcr%02d" "$WCR"

BUDGET=20
SEED=987657
STEPS=1

python code/scripts/learning/c22b_train_cli_v1.py \
  --budget "$BUDGET" \
  --w-cr "$WCR" \
  --seed "$SEED" \
  --steps "$STEPS"

RUN="B_N020_seed987657_steps1"
TRAIN="results/learning/global_pinn/C22B_${TAG}_v1_train"
AUDIT="results/learning/global_pinn/C22B_${TAG}_v1_audit"

test -s "$TRAIN/$RUN/checkpoint.pt"

python \
  "code/scripts/learning/c22b_${TAG}_audit_cli_v1.py" \
  --branch B \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --steps "$STEPS"

python - "$AUDIT/$RUN/pointwise.csv" <<'PY'
import sys
import pandas as pd
x = pd.read_csv(sys.argv[1])
assert len(x) == 5403, len(x)
print("FULL DOMAIN: 5403 PASS")
PY

echo "C22B SMOKE PASS: w_cr=$WCR"
'''

safe_text(
    HPC / "C22B_SMOKE_v1.slurm",
    smoke,
)

# ----------------------------------------------------------
# 5. SLURM GATE: VERIFY NUMERICAL EFFECT
# ----------------------------------------------------------

gate = r'''#!/bin/bash
#SBATCH --job-name=C22B_GATE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --output=results/logs/C22B_GATE_%j.out
#SBATCH --error=results/logs/C22B_GATE_%j.err

set -euo pipefail

cd "$WORK/Part_III"

python - "$C22B_SMOKE_JOBID" <<'PY'
from pathlib import Path
import math
import re
import sys

job_id = sys.argv[1]

values = {}

for i, weight in enumerate((3, 6)):
    path = Path(
        f"results/logs/C22B_SMOKE_{job_id}_{i}.out"
    )
    text = path.read_text()

    if f"C22B SMOKE PASS: w_cr={weight}" not in text:
        raise RuntimeError(f"Smoke incomplete: {path}")

    registered = re.findall(
        r'"cr_anchor"\s*:\s*([0-9.eE+-]+)',
        text
    )

    if not registered:
        raise RuntimeError(
            f"Missing cr_anchor weight in {path}"
        )

    actual = float(registered[-1])

    if not math.isclose(actual, weight):
        raise RuntimeError(
            f"w_cr={weight}: recorded weight is {actual}"
        )

    m = re.search(
        r'B step=\s*1\s*\|[^\n]*?'
        r'\btotal=([0-9.eE+-]+)',
        text
    )

    if not m:
        raise RuntimeError(
            f"Missing initial total loss: {path}"
        )

    values[weight] = float(m.group(1))

print("Initial total losses:", values)

if not all(math.isfinite(v) for v in values.values()):
    raise RuntimeError("Non-finite initial loss")

if abs(values[6] - values[3]) < 1e-5:
    raise RuntimeError(
        "Changing w_cr has no detectable numerical effect "
        "on the initial loss. Stopping the campaign."
    )

print("C22B NUMERICAL WEIGHT GATE: PASS")
PY
'''

safe_text(
    HPC / "C22B_GATE_v1.slurm",
    gate,
)

# ----------------------------------------------------------
# 6. 12 PARALLEL TRAININGS + FULL AUDITS
# ----------------------------------------------------------

main = r'''#!/bin/bash
#SBATCH --job-name=C22B_WCR
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --array=0-11%12
#SBATCH --output=results/logs/C22B_WCR_%A_%a.out
#SBATCH --error=results/logs/C22B_WCR_%A_%a.err

set -euo pipefail

ROOT="$WORK/Part_III"
cd "$ROOT"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WEIGHTS=(3 6)
BUDGETS=(20 28)
SEEDS=(12345 23456 34567)

IW=$((SLURM_ARRAY_TASK_ID / 6))
IB=$(((SLURM_ARRAY_TASK_ID % 6) / 3))
IS=$((SLURM_ARRAY_TASK_ID % 3))

WCR="${WEIGHTS[$IW]}"
BUDGET="${BUDGETS[$IB]}"
SEED="${SEEDS[$IS]}"
STEPS=10000

printf -v TAG "wcr%02d" "$WCR"
printf -v BN "%03d" "$BUDGET"

RUN="B_N${BN}_seed${SEED}_steps${STEPS}"
TRAIN="results/learning/global_pinn/C22B_${TAG}_v1_train"
AUDIT="results/learning/global_pinn/C22B_${TAG}_v1_audit"

echo "=================================================="
echo "C22B TRAINING $RUN w_cr=$WCR"
echo "task=$SLURM_ARRAY_TASK_ID"
echo "=================================================="

python code/scripts/learning/c22b_train_cli_v1.py \
  --budget "$BUDGET" \
  --w-cr "$WCR" \
  --seed "$SEED" \
  --steps "$STEPS"

test -s "$TRAIN/$RUN/checkpoint.pt"

echo "========== FULL-DOMAIN MODAL AUDIT =========="

python \
  "code/scripts/learning/c22b_${TAG}_audit_cli_v1.py" \
  --branch B \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --steps "$STEPS"

python - "$AUDIT/$RUN/pointwise.csv" <<'PY'
import sys
import pandas as pd

p = sys.argv[1]
x = pd.read_csv(p, low_memory=False)

assert len(x) == 5403, (p, len(x))
assert x.global_index.is_unique

print("FULL-DOMAIN AUDIT: 5403 PASS")
PY

echo "C22B RUN PASS: $RUN w_cr=$WCR"
'''

safe_text(
    HPC / "C22B_MAIN_v1.slurm",
    main,
)

manifest = {
    "experiment": "C22B_cr_weight_ablation_v1",
    "budgets": list(BUDGETS),
    "weights_cr": list(WEIGHTS),
    "seeds": list(SEEDS),
    "steps": STEPS,
    "other_weights_unchanged": True,
    "dataset_origin": {
        "B20": "C18_strict",
        "B28": "C20B_targeted_v2",
    },
}

safe_text(
    META / "C22B_MANIFEST.json",
    json.dumps(manifest, indent=2) + "\n",
)

print("\nC22B PREPARATION: PASS")

# ----------------------------------------------------------
# 7. SUBMISSION
# ----------------------------------------------------------

ids_path = META / "C22B_JOB_IDS.env"

if ids_path.exists():
    print(
        "\nAlready submitted according to:",
        ids_path
    )
    print(ids_path.read_text())
    sys.exit(0)

partial_path = META / "C22B_PARTIAL_SUBMISSION.txt"

if partial_path.exists():
    raise RuntimeError(
        f"Existing partial submission: {partial_path}. "
        "Refusing duplicate jobs."
    )

def submit(args):
    result = subprocess.run(
        ["sbatch", "--parsable", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise RuntimeError(
            f"Unexpected sbatch response: {result.stdout}"
        )
    return job_id

smoke_id = submit([
    str(HPC / "C22B_SMOKE_v1.slurm")
])

partial_path.write_text(
    f"SMOKE={smoke_id}\n"
)

gate_id = submit([
    f"--dependency=afterok:{smoke_id}",
    f"--export=ALL,C22B_SMOKE_JOBID={smoke_id}",
    str(HPC / "C22B_GATE_v1.slurm"),
])

partial_path.write_text(
    f"SMOKE={smoke_id}\nGATE={gate_id}\n"
)

main_id = submit([
    f"--dependency=afterok:{gate_id}",
    str(HPC / "C22B_MAIN_v1.slurm"),
])

ids_path.write_text(
    f"C22B_SMOKE_JOBID={smoke_id}\n"
    f"C22B_GATE_JOBID={gate_id}\n"
    f"C22B_MAIN_JOBID={main_id}\n"
)

partial_path.unlink()

print("\n==============================================")
print("C22B SUBMITTED")
print("==============================================")
print("SMOKE :", smoke_id)
print("GATE  :", gate_id)
print("MAIN  :", main_id)
print("ARRAY : 12 runs")
print("==============================================")
