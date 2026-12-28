#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import json
import py_compile
import shutil
import subprocess

ROOT = Path.cwd()
CODE = ROOT / "code/scripts/learning"
HPC = ROOT / "code/scripts/hpc"
RES = ROOT / "results/learning/global_pinn"
DATA = ROOT / "assets/anchors"

BASE = "C24B_B34_targeted_v1"

VARIANTS = {
    "C25A": ("C25A_B34_ciweight025_v1", 0.25, 987671),
    "C25B": ("C25B_B34_ciweight100_v1", 1.00, 987672),
}

SCRIPTS = (
    "train_v1.py",
    "train_cli_v1.py",
    "audit_impl_v1.py",
    "audit_cli_v1.py",
)

SLURM = (
    "SMOKE_v1.slurm",
    "MAIN_v1.slurm",
)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_safe(p, content):
    p.parent.mkdir(parents=True, exist_ok=True)

    if p.exists():
        if p.read_text() != content:
            raise RuntimeError(f"Refusing overwrite: {p}")
    else:
        p.write_text(content)


def copy_safe(src, dst):
    if not src.is_file():
        raise FileNotFoundError(src)

    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists():
        if digest(src) != digest(dst):
            raise RuntimeError(f"Different existing copy: {dst}")
    else:
        shutil.copy2(src, dst)


def rename_owned(text, prefix, tag):
    # Replace the entire experiment tag first.
    text = text.replace(BASE, tag)

    # Then rename only our own helper scripts and labels.
    text = text.replace("c24b_", prefix.lower() + "_")
    text = text.replace("C24B_", prefix + "_")

    return text


def patch_lci(text, lam):
    tree = ast.parse(text)

    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "Lci"
    ]

    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one Lci assignment"
        )

    node = matches[0]

    expr = ast.unparse(node.value).replace(" ", "")

    if expr != "torch.mean((ci-ci_ref)**2)":
        raise RuntimeError(
            "Unexpected original Lci: " + expr
        )

    lines = text.splitlines(keepends=True)

    start = node.lineno - 1
    end = node.end_lineno

    first = lines[start]
    indent = first[:len(first) - len(first.lstrip())]

    replacement = [
        indent + "Lci = torch.mean(\n",
        indent + "    (ci - ci_ref) ** 2\n",
        indent + "    * (\n",
        indent + "        1.0\n",
        indent + f"        + {lam:.2f}\n",
        indent + "        * (0.05 / (ci_ref + 0.01)) ** 2\n",
        indent + "    )\n",
        indent + ")\n",
    ]

    result = "".join(
        lines[:start]
        + replacement
        + lines[end:]
    )

    ast.parse(result)

    return result


def submit(path, dependency=None):
    cmd = ["sbatch", "--parsable"]

    if dependency:
        cmd.append(
            f"--dependency=afterok:{dependency}"
        )

    cmd.append(str(path))

    r = subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )

    job = r.stdout.strip().split(";")[0]

    if not job.isdigit():
        raise RuntimeError(
            f"Unexpected sbatch output: {r.stdout}"
        )

    return job


# Verify frozen baseline.
sources = [
    CODE / f"c24b_{name}"
    for name in SCRIPTS
] + [
    HPC / f"C24B_{name}"
    for name in SLURM
]

for p in sources:
    if not p.is_file():
        raise FileNotFoundError(p)

base_train = (
    CODE / "c24b_train_v1.py"
).read_text()

assert 'weights["cr_anchor"] = 6.0' in base_train
assert 'weights["ci_negative"] = 100.0' in base_train

print("C24B FROZEN BASELINE: PASS")


# Generate both experiments before any submission.
for prefix, (tag, lam, smoke_seed) in VARIANTS.items():

    print(f"\n========== PREPARE {prefix} ==========")

    out = RES / (tag + "_sweep")
    out.mkdir(parents=True, exist_ok=True)

    # Identical B34 datasets, separate versioned paths.
    for name in (
        "C12D_ANCHORS_B_N034.csv",
        "C12D_EVAL_B_N034.csv",
    ):
        copy_safe(
            DATA / BASE / name,
            DATA / tag / name,
        )

    import pandas as pd

    a = pd.read_csv(
        DATA / tag / "C12D_ANCHORS_B_N034.csv"
    )
    e = pd.read_csv(
        DATA / tag / "C12D_EVAL_B_N034.csv"
    )

    assert len(a) == 34
    assert len(e) == 5369
    assert a.global_index.is_unique
    assert e.global_index.is_unique

    assert not (
        set(a.global_index)
        & set(e.global_index)
    )

    # Clone and patch only the Lci expression.
    for name in SCRIPTS:
        src = CODE / f"c24b_{name}"
        dst = CODE / f"{prefix.lower()}_{name}"

        content = rename_owned(
            src.read_text(), prefix, tag
        )

        if name == "train_v1.py":
            content = patch_lci(content, lam)

        ast.parse(content)
        write_safe(dst, content)

        py_compile.compile(
            str(dst),
            doraise=True,
        )

    # Clone the already validated C24B Slurm scripts.
    for name in SLURM:
        src = HPC / f"C24B_{name}"
        dst = HPC / f"{prefix}_{name}"

        content = rename_owned(
            src.read_text(), prefix, tag
        )

        if name == "SMOKE_v1.slurm":
            old = "SEED=987663"
            new = f"SEED={smoke_seed}"

            if content.count(old) != 1:
                raise RuntimeError(
                    "Unexpected smoke seed configuration"
                )

            content = content.replace(old, new)

        if name == "MAIN_v1.slurm":
            # At most one simultaneous run per ablation.
            old = "--array=0-2%3"
            new = "--array=0-2%1"

            if content.count(old) != 1:
                raise RuntimeError(
                    "Unexpected Slurm array configuration"
                )

            content = content.replace(old, new)

        if BASE in content or "c24b_" in content:
            raise RuntimeError(
                "Old C24B reference in new Slurm script"
            )

        write_safe(dst, content)

    train = CODE / f"{prefix.lower()}_train_v1.py"
    cli = CODE / f"{prefix.lower()}_audit_cli_v1.py"

    if BASE in train.read_text():
        raise RuntimeError("Old dataset path remains")

    if (
        "code.models.global_kh_pinn_c24a_v1"
        in train.read_text() + cli.read_text()
    ):
        raise RuntimeError(
            "Unexpected Softplus architecture"
        )

    for seed in (12345, 23456, 34567):
        run = f"B_N034_seed{seed}_steps10000"

        for suffix in ("train", "audit"):
            p = RES / f"{tag}_{suffix}" / run

            if p.exists():
                raise RuntimeError(
                    f"Existing results, refusing overwrite: {p}"
                )

    manifest = {
        "experiment": tag,
        "lambda_ci": lam,
        "reference": BASE,
        "budget": 34,
        "steps": 10000,
        "seeds": [12345, 23456, 34567],
        "architecture": "code.models.global_kh_pinn",
        "changed_loss": "ci_anchor_only",
        "frozen_source_hashes": {
            str(p.relative_to(ROOT)): digest(p)
            for p in sources
        },
    }

    write_safe(
        out / f"{prefix}_MANIFEST.json",
        json.dumps(manifest, indent=2) + "\n",
    )

    print(f"{prefix} PREPARATION: PASS")
    print(f"lambda={lam}")


print("\n========== SUBMISSION ==========")

for prefix, (tag, lam, smoke_seed) in VARIANTS.items():

    out = RES / (tag + "_sweep")
    ids = out / f"{prefix}_JOB_IDS.env"
    partial = out / f"{prefix}_PARTIAL_SUBMISSION.txt"

    if ids.exists():
        print(f"{prefix}: already submitted")
        print(ids.read_text())
        continue

    if partial.exists():
        raise RuntimeError(
            f"Partial submission requires review: {partial}"
        )

    smoke_id = submit(
        HPC / f"{prefix}_SMOKE_v1.slurm"
    )

    partial.write_text(
        f"SMOKE={smoke_id}\n"
    )

    main_id = submit(
        HPC / f"{prefix}_MAIN_v1.slurm",
        dependency=smoke_id,
    )

    ids.write_text(
        f"{prefix}_SMOKE_JOBID={smoke_id}\n"
        f"{prefix}_MAIN_JOBID={main_id}\n"
    )

    partial.unlink()

    print(f"{prefix} SUBMITTED: PASS")
    print("SMOKE:", smoke_id)
    print("MAIN: ", main_id)

print("\nC25 PREPARATION AND SUBMISSION: PASS")
