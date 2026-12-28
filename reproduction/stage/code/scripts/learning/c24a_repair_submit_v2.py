#!/usr/bin/env python3

import ast
import hashlib
import json
import py_compile
import re
import subprocess
from pathlib import Path

ROOT = Path.cwd()
CODE = ROOT / "code/scripts/learning"
HPC = ROOT / "code/scripts/hpc"
LOGS = ROOT / "results/logs"

TAG = "C24A_B28_spbeta10_v1"
OLD_TAG = "C23B_wcr06_wneg0100_v1"

OLD_MODEL = "code.models.global_kh_pinn"
NEW_MODEL = "code.models.global_kh_pinn_c24a_v1"

OUT = (
    ROOT / "results/learning/global_pinn"
    / f"{TAG}_sweep"
)

OUT.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)


def save_safe(path, content):
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(
                f"Refusing to overwrite: {path}"
            )
    else:
        path.write_text(content)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_model_replace(text):
    """
    Replace only:
        code.models.global_kh_pinn

    Preserve:
        code.models.global_kh_pinn_A_corefactor
        and every other suffixed module.
    """

    pattern = (
        r"code\.models\.global_kh_pinn"
        r"(?![A-Za-z0-9_])"
    )

    result, count = re.subn(
        pattern,
        NEW_MODEL,
        text,
    )

    return result, count


def imported_modules(source):
    tree = ast.parse(source)
    modules = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            modules.append(node.module)

        elif isinstance(node, ast.Import):
            modules.extend(
                alias.name for alias in node.names
            )

    return modules


print("========== CHECK C24 TRAINER AND MODEL ==========")

model = ROOT / "code/models/global_kh_pinn_c24a_v1.py"
trainer = CODE / "c24a_train_v1.py"

for path in (model, trainer):
    if not path.is_file():
        raise FileNotFoundError(path)

if (
    "torch.nn.functional.softplus(ci, beta=10.0)"
    not in model.read_text()
):
    raise RuntimeError(
        "Softplus transformation missing in C24 model"
    )

if NEW_MODEL not in imported_modules(trainer.read_text()):
    raise RuntimeError(
        "C24 trainer does not import the C24 model"
    )

print("C24 TRAINER + SOFTPLUS MODEL: PASS")


print("\n========== REBUILD AUDITORS FROM C23 ==========")

src_impl = CODE / "c23b_wcr06_wneg0100_audit_impl_v1.py"
src_cli = CODE / "c23b_wcr06_wneg0100_audit_cli_v1.py"

for path in (src_impl, src_cli):
    if not path.is_file():
        raise FileNotFoundError(path)

impl, n_impl = exact_model_replace(
    src_impl.read_text().replace(OLD_TAG, TAG)
)

cli, n_cli = exact_model_replace(
    src_cli.read_text()
    .replace(OLD_TAG, TAG)
    .replace(
        "c23b_wcr06_wneg0100_audit_impl_v1",
        "c24a_audit_impl_v2",
    )
)

if n_impl + n_cli == 0:
    raise RuntimeError(
        "No exact base model import found in C23 auditors"
    )

impl_path = CODE / "c24a_audit_impl_v2.py"
cli_path = CODE / "c24a_audit_cli_v2.py"

for name, source in (
    ("implementation", impl),
    ("CLI", cli),
):
    mods = imported_modules(source)

    if OLD_MODEL in mods:
        raise RuntimeError(
            f"Old base model remains in {name}"
        )

    if any(
        "global_kh_pinn_c24a_v1_A_corefactor" in str(m)
        for m in mods
    ):
        raise RuntimeError(
            f"Malformed auxiliary import in {name}"
        )

if NEW_MODEL not in (
    imported_modules(impl)
    + imported_modules(cli)
):
    raise RuntimeError(
        "C24 model is not imported by the auditors"
    )

if "c24a_audit_impl_v2" not in cli:
    raise RuntimeError(
        "Audit CLI is not pointing to V2 implementation"
    )

save_safe(impl_path, impl)
save_safe(cli_path, cli)

for p in (model, trainer, impl_path, cli_path):
    py_compile.compile(str(p), doraise=True)

print("C24 AUDIT IMPLEMENTATION V2: PASS")
print("C24 AUDIT CLI V2: PASS")

print("\n========== EXACT MODEL IMPORTS ==========")

for name, source in (
    ("trainer", trainer.read_text()),
    ("audit_impl", impl),
    ("audit_cli", cli),
):
    mods = imported_modules(source)

    print(name)
    for mod in mods:
        if mod and "global_kh_pinn" in mod:
            print("  ", mod)


print("\n========== CREATE VERSIONED SLURM SCRIPTS ==========")

smoke_old = HPC / "C24A_SMOKE_v1.slurm"
main_old = HPC / "C24A_MAIN_v1.slurm"

if not smoke_old.is_file() or not main_old.is_file():
    raise RuntimeError(
        "Original C24 Slurm scripts not found"
    )

smoke = smoke_old.read_text()

replacements_smoke = {
    "--job-name=C24A_SMK":
        "--job-name=C24A2_SMK",

    "results/logs/C24A_SMOKE_":
        "results/logs/C24A2_SMOKE_",

    "c24a_audit_cli_v1.py":
        "c24a_audit_cli_v2.py",

    "SEED=987659":
        "SEED=987660",
}

for old, new in replacements_smoke.items():
    if old not in smoke:
        raise RuntimeError(
            f"Smoke replacement target absent: {old}"
        )
    smoke = smoke.replace(old, new)

main = main_old.read_text()

replacements_main = {
    "--job-name=C24A_SP":
        "--job-name=C24A2_SP",

    "results/logs/C24A_SP_":
        "results/logs/C24A2_SP_",

    "c24a_audit_cli_v1.py":
        "c24a_audit_cli_v2.py",
}

for old, new in replacements_main.items():
    if old not in main:
        raise RuntimeError(
            f"Main replacement target absent: {old}"
        )
    main = main.replace(old, new)

smoke_path = HPC / "C24A_SMOKE_v2.slurm"
main_path = HPC / "C24A_MAIN_v2.slurm"

save_safe(smoke_path, smoke)
save_safe(main_path, main)

print("C24A SMOKE V2: PASS")
print("C24A MAIN V2: PASS")


print("\n========== PRE-SUBMISSION SAFETY ==========")

result_root = ROOT / "results/learning/global_pinn"

# Avoid overwriting any previous full-length training.
for seed in (12345, 23456, 34567):
    run = f"B_N028_seed{seed}_steps10000"

    for kind in ("train", "audit"):
        directory = result_root / f"{TAG}_{kind}" / run

        if directory.exists():
            raise RuntimeError(
                f"Existing C24 run directory: {directory}. "
                "Refusing to overwrite."
            )

manifest = {
    "experiment": TAG,
    "repair": "v2_exact_model_imports",
    "softplus_beta": 10,
    "budget": 28,
    "seeds": [12345, 23456, 34567],
    "steps": 10000,
    "trainer_sha256": sha(trainer),
    "model_sha256": sha(model),
    "audit_impl_v2_sha256": sha(impl_path),
    "audit_cli_v2_sha256": sha(cli_path),
    "source_auditors": {
        str(src_impl.relative_to(ROOT)): sha(src_impl),
        str(src_cli.relative_to(ROOT)): sha(src_cli),
    },
}

save_safe(
    OUT / "C24A_V2_REPAIR_MANIFEST.json",
    json.dumps(manifest, indent=2) + "\n"
)

print("PRE-SUBMISSION CHECKS: PASS")


print("\n========== SUBMISSION ==========")

ids = OUT / "C24A_V2_JOB_IDS.env"
partial = OUT / "C24A_V2_PARTIAL_SUBMISSION.txt"

if ids.exists():
    print("Already submitted:")
    print(ids.read_text())
    raise SystemExit(0)

if partial.exists():
    raise RuntimeError(
        f"Partial submission exists: {partial}"
    )


def submit(args):
    r = subprocess.run(
        ["sbatch", "--parsable", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    job = r.stdout.strip().split(";")[0]

    if not job.isdigit():
        raise RuntimeError(
            f"Unexpected sbatch response: {r.stdout}"
        )

    return job


smoke_id = submit([str(smoke_path)])

partial.write_text(f"SMOKE={smoke_id}\n")

main_id = submit([
    f"--dependency=afterok:{smoke_id}",
    str(main_path),
])

ids.write_text(
    f"C24A_V2_SMOKE_JOBID={smoke_id}\n"
    f"C24A_V2_MAIN_JOBID={main_id}\n"
)

partial.unlink()

print("\nC24A V2 SUBMITTED: PASS")
print("SMOKE =", smoke_id)
print("MAIN  =", main_id)
print("3 full runs, conditional on successful smoke")
