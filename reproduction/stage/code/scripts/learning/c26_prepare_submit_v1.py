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
RESULTS = ROOT / "results/learning/global_pinn"

BASE = "C24B_B34_targeted_v1"
TAG = "C26_B34_wcr08_v1"

DATA = ROOT / "assets/anchors" / TAG
OUT = RESULTS / (TAG + "_sweep")

DATA.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_safe(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(
                "Refusing overwrite: " + str(path)
            )
    else:
        path.write_text(content)


def copy_safe(source, target):
    if not source.is_file():
        raise FileNotFoundError(source)

    if target.exists():
        if digest(source) != digest(target):
            raise RuntimeError(
                "Different existing dataset: " + str(target)
            )
    else:
        shutil.copy2(source, target)


def transform(source):
    return (
        source.replace(BASE, TAG)
        .replace("c24b_", "c26_")
        .replace("C24B_", "C26_")
    )


print("========== DATASETS ==========")

for name in (
    "C12D_ANCHORS_B_N034.csv",
    "C12D_EVAL_B_N034.csv",
):
    copy_safe(
        ROOT / "assets/anchors" / BASE / name,
        DATA / name,
    )

anchors = pd.read_csv(
    DATA / "C12D_ANCHORS_B_N034.csv"
)
evaluation = pd.read_csv(
    DATA / "C12D_EVAL_B_N034.csv"
)

assert len(anchors) == 34
assert len(evaluation) == 5369
assert anchors.global_index.is_unique
assert evaluation.global_index.is_unique
assert not (
    set(anchors.global_index)
    & set(evaluation.global_index)
)

print("B34 DATASETS: PASS")


print("\n========== TRAINER ==========")

source_train = CODE / "c24b_train_v1.py"
target_train = CODE / "c26_train_v1.py"

original = source_train.read_text()

old_weight = 'weights["cr_anchor"] = 6.0'
new_weight = 'weights["cr_anchor"] = 8.0'

if original.count(old_weight) != 1:
    raise RuntimeError(
        "Expected exactly one w_cr=6 assignment"
    )

train = transform(
    original.replace(old_weight, new_weight)
)

if BASE in train:
    raise RuntimeError("Old experiment tag remains")

if train.count(new_weight) != 1:
    raise RuntimeError("w_cr=8 assignment missing")

if 'weights["ci_negative"] = 100.0' not in train:
    raise RuntimeError("Negative penalty changed")

if "global_kh_pinn_c24a_v1" in train:
    raise RuntimeError("Unexpected Softplus architecture")

ast.parse(train)
write_safe(target_train, train)

print("ONLY LOSS WEIGHT CHANGED: w_cr=6 -> 8")


print("\n========== CLI AND AUDITORS ==========")

for name in (
    "train_cli_v1.py",
    "audit_impl_v1.py",
    "audit_cli_v1.py",
):
    source = CODE / ("c24b_" + name)
    target = CODE / ("c26_" + name)

    content = transform(source.read_text())

    if BASE in content or "c24b_" in content:
        raise RuntimeError(
            "Old reference remains: " + name
        )

    ast.parse(content)
    write_safe(target, content)

for name in (
    "train_v1.py",
    "train_cli_v1.py",
    "audit_impl_v1.py",
    "audit_cli_v1.py",
):
    py_compile.compile(
        str(CODE / ("c26_" + name)),
        doraise=True,
    )

print("C26 PYTHON SCRIPTS: PASS")


print("\n========== SLURM ==========")

for name in ("SMOKE_v1.slurm", "MAIN_v1.slurm"):
    source = HPC / ("C24B_" + name)
    target = HPC / ("C26_" + name)

    content = transform(source.read_text())

    if name == "SMOKE_v1.slurm":
        if content.count("SEED=987663") != 1:
            raise RuntimeError(
                "Unexpected smoke seed"
            )

        content = content.replace(
            "SEED=987663",
            "SEED=987665",
        )

    if name == "MAIN_v1.slurm":
        if content.count("--array=0-2%3") != 1:
            raise RuntimeError(
                "Unexpected Slurm array"
            )

        content = content.replace(
            "--array=0-2%3",
            "--array=0-2%3",
        )

    if BASE in content or "c24b_" in content:
        raise RuntimeError(
            "Old Slurm reference remains"
        )

    write_safe(target, content)

print("C26 SLURM SCRIPTS: PASS")


print("\n========== REPRODUCIBILITY ==========")

manifest = {
    "experiment": TAG,
    "baseline": BASE,
    "purpose": "final w_cr ablation",
    "only_change": {
        "w_cr_old": 6.0,
        "w_cr_new": 8.0,
    },
    "budget": 34,
    "steps": 10000,
    "seeds": [12345, 23456, 34567],
    "same_dataset_as_baseline": True,
    "model_architecture": "code.models.global_kh_pinn",
    "source_train_sha256": digest(source_train),
    "generated_train_sha256": digest(target_train),
    "anchor_dataset_sha256": digest(
        DATA / "C12D_ANCHORS_B_N034.csv"
    ),
    "evaluation_dataset_sha256": digest(
        DATA / "C12D_EVAL_B_N034.csv"
    ),
}

write_safe(
    OUT / "C26_MANIFEST.json",
    json.dumps(manifest, indent=2) + "\n",
)

print("C26 MANIFEST: PASS")


print("\n========== SUBMISSION ==========")

ids = OUT / "C26_JOB_IDS.env"
partial = OUT / "C26_PARTIAL_SUBMISSION.txt"

if ids.exists():
    print("C26 already submitted:")
    print(ids.read_text())
    raise SystemExit(0)

if partial.exists():
    raise RuntimeError(
        "Partial submission requires inspection: "
        + str(partial)
    )

for seed in (12345, 23456, 34567):
    run = f"B_N034_seed{seed}_steps10000"

    for suffix in ("train", "audit"):
        directory = RESULTS / f"{TAG}_{suffix}" / run

        if directory.exists():
            raise RuntimeError(
                "Existing C26 run: " + str(directory)
            )


def submit(args):
    p = subprocess.run(
        ["sbatch", "--parsable", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    jobid = p.stdout.strip().split(";")[0]

    if not jobid.isdigit():
        raise RuntimeError(
            "Unexpected sbatch output: " + p.stdout
        )

    return jobid


smoke_job = submit([
    str(HPC / "C26_SMOKE_v1.slurm")
])

partial.write_text(
    f"SMOKE={smoke_job}\n"
)

main_job = submit([
    f"--dependency=afterok:{smoke_job}",
    str(HPC / "C26_MAIN_v1.slurm"),
])

ids.write_text(
    f"C26_SMOKE_JOBID={smoke_job}\n"
    f"C26_MAIN_JOBID={main_job}\n"
)

partial.unlink()

print("\nC26 SUBMITTED: PASS")
print("SMOKE:", smoke_job)
print("MAIN:", main_job)
