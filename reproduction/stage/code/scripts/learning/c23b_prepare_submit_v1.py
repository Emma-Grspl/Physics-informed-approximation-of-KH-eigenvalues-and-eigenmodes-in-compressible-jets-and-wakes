#!/usr/bin/env python3

import ast
import hashlib
import json
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys

import pandas as pd

ROOT = Path.cwd()
CODE = ROOT / "code/scripts/learning"
HPC = ROOT / "code/scripts/hpc"
RESULTS = ROOT / "results/learning/global_pinn"
DATA = ROOT / "assets/anchors/C23B_weight_v1"
OUT = RESULTS / "C23B_weight_v1_sweep"

WCR_VALUES = (3, 6)
WNEG_VALUES = (100, 1000)
SEEDS = (12345, 23456, 34567)

for d in (CODE, HPC, DATA, OUT, ROOT / "results/logs"):
    d.mkdir(parents=True, exist_ok=True)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_new(p, content):
    if p.exists():
        if p.read_text() != content:
            raise RuntimeError(
                f"Refusing to overwrite different file: {p}"
            )
    else:
        p.write_text(content)


def copy_new(src, dst):
    if not src.is_file():
        raise FileNotFoundError(src)
    if dst.exists():
        if digest(src) != digest(dst):
            raise RuntimeError(
                f"Existing dataset differs: {dst}"
            )
    else:
        shutil.copy2(src, dst)


def tag(wcr, wneg):
    return f"wcr{wcr:02d}_wneg{wneg:04d}"


def patch_negative_weight(source, value):

    tree = ast.parse(source)
    matches = []

    for node in ast.walk(tree):

        if not isinstance(node, ast.Assign):
            continue

        if not any(
            isinstance(t, ast.Name) and t.id == "total"
            for t in node.targets
        ):
            continue

        expr = ast.unparse(node.value)

        if (
            "weights[name]" in expr
            and "losses.items()" in expr
        ):
            matches.append(node)

    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one weighted loss aggregation; "
            f"found {len(matches)}"
        )

    node = matches[0]
    lines = source.splitlines(keepends=True)

    line = lines[node.lineno - 1]
    indent = line[:len(line) - len(line.lstrip())]

    injection = (
        indent
        + f'weights["ci_negative"] = {float(value)!r}\n'
    )

    lines.insert(node.lineno - 1, injection)

    result = "".join(lines)
    parsed = ast.parse(result)

    # Verify that the new assignment is directly before
    # the actual loss aggregation.
    valid = False

    for parent in ast.walk(parsed):
        body = getattr(parent, "body", None)
        if not isinstance(body, list):
            continue

        for i in range(len(body) - 1):
            a, b = body[i:i+2]

            if not (
                isinstance(a, ast.Assign)
                and isinstance(b, ast.Assign)
            ):
                continue

            if not (
                isinstance(a.targets[0], ast.Subscript)
                and isinstance(b.targets[0], ast.Name)
                and b.targets[0].id == "total"
            ):
                continue

            if (
                ast.unparse(a.targets[0])
                == "weights['ci_negative']"
                and isinstance(a.value, ast.Constant)
                and float(a.value.value) == float(value)
            ):
                valid = True

    if not valid:
        raise RuntimeError(
            "New negative penalty was not placed "
            "directly before total loss"
        )

    return result


print("========== DATASETS ==========")

for budget in (20, 28):

    filename_a = f"C12D_ANCHORS_B_N{budget:03d}.csv"
    filename_e = f"C12D_EVAL_B_N{budget:03d}.csv"

    for filename in (filename_a, filename_e):
        copy_new(
            ROOT / "assets/anchors/C22B_weight_v1" / filename,
            DATA / filename,
        )

    a = pd.read_csv(DATA / filename_a)
    e = pd.read_csv(DATA / filename_e)

    assert len(a) == budget
    assert len(e) == 5403 - budget
    assert a.global_index.is_unique
    assert e.global_index.is_unique
    assert set(a.global_index).isdisjoint(
        set(e.global_index)
    )

    print(f"B{budget}: PASS")


print("\n========== TRAINERS AND AUDITORS ==========")

for wcr in WCR_VALUES:

    old = f"wcr{wcr:02d}"

    train_source = CODE / f"c22b_{old}_train_v1.py"
    audit_source = CODE / f"c22b_{old}_audit_impl_v1.py"
    cli_source = CODE / f"c22b_{old}_audit_cli_v1.py"

    for source in (
        train_source,
        audit_source,
        cli_source,
    ):
        if not source.is_file():
            raise FileNotFoundError(source)

    for wneg in WNEG_VALUES:

        name = tag(wcr, wneg)

        old_prefix = f"C22B_{old}_v1"
        new_prefix = f"C23B_{name}_v1"

        train = train_source.read_text().replace(
            old_prefix,
            new_prefix,
        ).replace(
            "assets/anchors/C22B_weight_v1",
            "assets/anchors/C23B_weight_v1",
        )

        if new_prefix not in train:
            raise RuntimeError(
                "Trainer output replacement failed"
            )

        if "assets/anchors/C23B_weight_v1" not in train:
            raise RuntimeError(
                "Trainer dataset replacement failed"
            )

        train = patch_negative_weight(
            train,
            wneg,
        )

        # Keep the previous, working cr coefficient.
        expected_cr = (
            f'weights["cr_anchor"] = {float(wcr)!r}'
        )

        if expected_cr not in train:
            raise RuntimeError(
                f"Expected cr coefficient missing: {expected_cr}"
            )

        train_dest = CODE / f"c23b_{name}_train_v1.py"

        write_new(
            train_dest,
            train,
        )

        impl_name = f"c23b_{name}_audit_impl_v1"

        audit_text = audit_source.read_text().replace(
            old_prefix,
            new_prefix,
        )

        audit_dest = CODE / (impl_name + ".py")

        write_new(
            audit_dest,
            audit_text,
        )

        cli_text = cli_source.read_text().replace(
            old_prefix,
            new_prefix,
        ).replace(
            f"c22b_{old}_audit_impl_v1",
            impl_name,
        )

        cli_dest = CODE / f"c23b_{name}_audit_cli_v1.py"

        write_new(
            cli_dest,
            cli_text,
        )

        for p in (
            train_dest,
            audit_dest,
            cli_dest,
        ):
            py_compile.compile(
                str(p),
                doraise=True,
            )

        print(
            f"{name}: "
            f"w_cr={wcr} "
            f"w_neg={wneg} "
            "PASS"
        )


wrapper = r'''#!/usr/bin/env python3
from pathlib import Path
import argparse
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]

parser = argparse.ArgumentParser()
parser.add_argument("--w-cr", type=int, required=True,
                    choices=[3, 6])
parser.add_argument("--w-neg", type=int, required=True,
                    choices=[100, 1000])
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--steps", type=int, default=10000)

args = parser.parse_args()

original = argparse._ActionsContainer.add_argument

def patched(self, *names, **kwargs):
    if "--budget" in names:
        kwargs["choices"] = [28]
    return original(self, *names, **kwargs)

argparse._ActionsContainer.add_argument = patched

name = f"wcr{args.w_cr:02d}_wneg{args.w_neg:04d}"

target = (
    ROOT / "code/scripts/learning"
    / f"c23b_{name}_train_v1.py"
)

sys.path.insert(0, str(ROOT))

sys.argv = [
    str(target),
    "--branch", "B",
    "--budget", "28",
    "--seed", str(args.seed),
    "--steps", str(args.steps),
]

print("C23 TRAIN:", name, "seed=", args.seed)

runpy.run_path(
    str(target),
    run_name="__main__",
)
'''

write_new(
    CODE / "c23b_train_cli_v1.py",
    wrapper,
)


smoke = r'''#!/bin/bash
#SBATCH --job-name=C23B_SMK
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --array=0-3
#SBATCH --output=results/logs/C23B_SMOKE_%A_%a.out
#SBATCH --error=results/logs/C23B_SMOKE_%A_%a.err

set -euo pipefail
cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

CR=(3 6)
NEG=(100 1000)

WCR=${CR[$((SLURM_ARRAY_TASK_ID / 2))]}
WNEG=${NEG[$((SLURM_ARRAY_TASK_ID % 2))]}

printf -v NAME "wcr%02d_wneg%04d" "$WCR" "$WNEG"

SEED=987658

python code/scripts/learning/c23b_train_cli_v1.py \
  --w-cr "$WCR" \
  --w-neg "$WNEG" \
  --seed "$SEED" \
  --steps 1

RUN="B_N028_seed987658_steps1"

TRAIN="results/learning/global_pinn/C23B_${NAME}_v1_train"
AUDIT="results/learning/global_pinn/C23B_${NAME}_v1_audit"

test -s "$TRAIN/$RUN/checkpoint.pt"

python \
  "code/scripts/learning/c23b_${NAME}_audit_cli_v1.py" \
  --branch B \
  --budget 28 \
  --seed "$SEED" \
  --steps 1

python - "$AUDIT/$RUN/pointwise.csv" <<'PY'
import sys
import pandas as pd
x = pd.read_csv(sys.argv[1])
assert len(x) == 5403
print("FULL DOMAIN: 5403 PASS")
PY

echo "C23B SMOKE PASS: $NAME"
'''

write_new(
    HPC / "C23B_SMOKE_v1.slurm",
    smoke,
)


gate = r'''#!/bin/bash
#SBATCH --job-name=C23B_GATE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --output=results/logs/C23B_GATE_%j.out
#SBATCH --error=results/logs/C23B_GATE_%j.err

set -euo pipefail

cd "$WORK/Part_III"

python - "$C23B_SMOKE_JOBID" <<'PY'
from pathlib import Path
import math
import re
import sys

job = sys.argv[1]
values = {}

for i, (wcr, wneg) in enumerate(
    [(3,100), (3,1000), (6,100), (6,1000)]
):

    name = f"wcr{wcr:02d}_wneg{wneg:04d}"
    path = Path(
        f"results/logs/C23B_SMOKE_{job}_{i}.out"
    )

    text = path.read_text()

    if f"C23B SMOKE PASS: {name}" not in text:
        raise RuntimeError(f"Smoke did not pass: {name}")

    cr = re.findall(
        r'"cr_anchor"\s*:\s*([0-9.eE+-]+)',
        text,
    )
    neg = re.findall(
        r'"ci_negative"\s*:\s*([0-9.eE+-]+)',
        text,
    )

    if not cr or not neg:
        raise RuntimeError(
            f"Missing weight metadata: {name}"
        )

    if not math.isclose(float(cr[-1]), wcr):
        raise RuntimeError(
            f"Wrong cr weight: {name}"
        )

    if not math.isclose(float(neg[-1]), wneg):
        raise RuntimeError(
            f"Wrong negative weight: {name}"
        )

    row = re.search(
        r'B step=\s*1\s*\|([^\n]+)',
        text,
    )

    if not row:
        raise RuntimeError(
            f"Missing first training step: {name}"
        )

    segment = row.group(1)

    def metric(key):
        m = re.search(
            rf'\b{key}=([0-9.eE+-]+)',
            segment,
        )
        if not m:
            raise RuntimeError(
                f"Missing {key}: {name}"
            )
        return float(m.group(1))

    values[(wcr,wneg)] = (
        metric("total"),
        metric("neg"),
    )

for wcr in (3,6):
    total100, neg100 = values[(wcr,100)]
    total1000, neg1000 = values[(wcr,1000)]

    if not math.isclose(
        neg100,
        neg1000,
        rel_tol=1e-10,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            f"First forward pass differs for w_cr={wcr}"
        )

    actual = total1000 - total100
    expected = 900 * neg100

    if actual <= 1e-5:
        raise RuntimeError(
            f"Negative weight had no measurable effect: "
            f"w_cr={wcr}"
        )

    if not math.isclose(
        actual,
        expected,
        rel_tol=0.01,
        abs_tol=1e-3,
    ):
        raise RuntimeError(
            f"Loss difference inconsistent with w_neg: "
            f"w_cr={wcr}, "
            f"actual={actual}, expected={expected}"
        )

    print(
        f"w_cr={wcr}: "
        f"delta_loss={actual:.7g}, "
        f"expected={expected:.7g}: PASS"
    )

print("C23B NUMERICAL GATE: PASS")
PY
'''

write_new(
    HPC / "C23B_GATE_v1.slurm",
    gate,
)


main = r'''#!/bin/bash
#SBATCH --job-name=C23B_NEG
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --array=0-11%12
#SBATCH --output=results/logs/C23B_NEG_%A_%a.out
#SBATCH --error=results/logs/C23B_NEG_%A_%a.err

set -euo pipefail
cd "$WORK/Part_III"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

CR=(3 6)
NEG=(100 1000)
SEEDS=(12345 23456 34567)

WCR=${CR[$((SLURM_ARRAY_TASK_ID / 6))]}
WNEG=${NEG[$(((SLURM_ARRAY_TASK_ID % 6) / 3))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}

printf -v NAME "wcr%02d_wneg%04d" "$WCR" "$WNEG"

RUN="B_N028_seed${SEED}_steps10000"

TRAIN="results/learning/global_pinn/C23B_${NAME}_v1_train"
AUDIT="results/learning/global_pinn/C23B_${NAME}_v1_audit"

echo "C23B: $NAME, seed=$SEED"

python code/scripts/learning/c23b_train_cli_v1.py \
  --w-cr "$WCR" \
  --w-neg "$WNEG" \
  --seed "$SEED" \
  --steps 10000

test -s "$TRAIN/$RUN/checkpoint.pt"

python \
  "code/scripts/learning/c23b_${NAME}_audit_cli_v1.py" \
  --branch B \
  --budget 28 \
  --seed "$SEED" \
  --steps 10000

python - "$AUDIT/$RUN/pointwise.csv" <<'PY'
import sys
import pandas as pd

x = pd.read_csv(sys.argv[1])

assert len(x) == 5403
assert x.global_index.is_unique

print("FULL DOMAIN: 5403 PASS")
PY

echo "C23B RUN PASS: $NAME seed=$SEED"
'''

write_new(
    HPC / "C23B_MAIN_v1.slurm",
    main,
)

manifest = {
    "experiment": "C23B_weight_v1",
    "budget": 28,
    "w_cr": list(WCR_VALUES),
    "w_neg": list(WNEG_VALUES),
    "seeds": list(SEEDS),
    "steps": 10000,
    "pde_weight": 100,
    "robin_weight": 3,
    "ci_anchor_weight": 6,
    "mode_anchor_weight": 0.6,
}

write_new(
    OUT / "C23B_MANIFEST.json",
    json.dumps(manifest, indent=2) + "\n",
)

print("\nC23B PREPARATION: PASS")

ids_file = OUT / "C23B_JOB_IDS.env"
partial = OUT / "C23B_PARTIAL_SUBMISSION.txt"

if ids_file.exists():
    print("Existing submission:")
    print(ids_file.read_text())
    sys.exit(0)

if partial.exists():
    raise RuntimeError(
        f"Partial prior submission exists: {partial}"
    )

def sbatch(args):
    result = subprocess.run(
        ["sbatch", "--parsable", *args],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )

    job = result.stdout.strip().split(";")[0]

    if not job.isdigit():
        raise RuntimeError(
            f"Unexpected sbatch output: {result.stdout}"
        )

    return job

smoke_id = sbatch([
    str(HPC / "C23B_SMOKE_v1.slurm")
])

partial.write_text(f"SMOKE={smoke_id}\n")

gate_id = sbatch([
    f"--dependency=afterok:{smoke_id}",
    f"--export=ALL,C23B_SMOKE_JOBID={smoke_id}",
    str(HPC / "C23B_GATE_v1.slurm"),
])

partial.write_text(
    f"SMOKE={smoke_id}\nGATE={gate_id}\n"
)

main_id = sbatch([
    f"--dependency=afterok:{gate_id}",
    str(HPC / "C23B_MAIN_v1.slurm"),
])

ids_file.write_text(
    f"C23B_SMOKE_JOBID={smoke_id}\n"
    f"C23B_GATE_JOBID={gate_id}\n"
    f"C23B_MAIN_JOBID={main_id}\n"
)

partial.unlink()

print("\n========== C23B SUBMITTED ==========")
print("SMOKE:", smoke_id)
print("GATE: ", gate_id)
print("MAIN: ", main_id)
print("12 main GPU runs")
