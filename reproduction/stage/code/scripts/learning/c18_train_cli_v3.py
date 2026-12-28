#!/usr/bin/env python3

import argparse
import json
import runpy
import subprocess
import sys
from pathlib import Path

import torch


ROOT = Path(
    __file__
).resolve().parents[3]

SCRIPT_DIR = (
    ROOT
    / "code/scripts/learning"
)

STAGE_ROOT = (
    ROOT
    / "results/learning/global_pinn"
    / "C18_checkpoint_stage"
)


# ============================================================
# Wrapper CLI
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--branch",
    required=True,
    choices=["A", "B"],
)

parser.add_argument(
    "--budget",
    required=True,
    type=int,
)

parser.add_argument(
    "--seed",
    required=True,
    type=int,
)

parser.add_argument(
    "--steps",
    required=True,
    type=int,
)

args = parser.parse_args()


if args.branch == "A":
    target = (
        SCRIPT_DIR
        / "c18_train_A_strict.py"
    )
else:
    target = (
        SCRIPT_DIR
        / "c18_train_B_strict.py"
    )


if not target.exists():
    raise FileNotFoundError(
        target
    )


# ============================================================
# Read actual trainer CLI
# ============================================================

probe = subprocess.run(
    [
        sys.executable,
        str(target),
        "--help",
    ],
    cwd=ROOT,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

if probe.returncode != 0:
    raise RuntimeError(
        probe.stdout
    )

help_text = probe.stdout


argv = []


if "--branch" in help_text:

    argv += [
        "--branch",
        args.branch,
    ]


if "--budget" not in help_text:
    raise RuntimeError(
        f"{target} has no --budget"
    )

argv += [
    "--budget",
    str(args.budget),
]


if "--seed" in help_text:

    argv += [
        "--seed",
        str(args.seed),
    ]


if "--steps" in help_text:

    argv += [
        "--steps",
        str(args.steps),
    ]


if "--core-scale" in help_text:

    if args.branch != "A":
        raise RuntimeError(
            "Unexpected --core-scale on B trainer"
        )

    argv += [
        "--core-scale",
        "1.0",
    ]


if "--device" in help_text:

    argv += [
        "--device",
        "cuda",
    ]


# ============================================================
# Canonical C18 run name
# ============================================================

run = (
    f"{args.branch}_"
    f"N{args.budget:03d}_"
    f"seed{args.seed}_"
    f"steps{args.steps}"
)

stage_dir = (
    STAGE_ROOT
    / run
)

stage_dir.mkdir(
    parents=True,
    exist_ok=True,
)

staged_ckpt = (
    stage_dir
    / "checkpoint.pt"
)


if staged_ckpt.is_symlink():
    staged_ckpt.unlink()
elif staged_ckpt.exists():
    raise RuntimeError(
        f"Refusing to overwrite "
        f"{staged_ckpt}"
    )


# ============================================================
# Remove ONLY old argparse budget choices.
# ============================================================

original_add_argument = (
    argparse.ArgumentParser.add_argument
)


def patched_add_argument(
    self,
    *name_or_flags,
    **kwargs,
):

    if "--budget" in name_or_flags:
        kwargs.pop(
            "choices",
            None,
        )

    return original_add_argument(
        self,
        *name_or_flags,
        **kwargs,
    )


argparse.ArgumentParser.add_argument = (
    patched_add_argument
)


# ============================================================
# Intercept actual checkpoint save.
#
# No guessing of output directory.
# ============================================================

original_torch_save = (
    torch.save
)

captured = []


def captured_save(
    obj,
    f,
    *save_args,
    **save_kwargs,
):

    result = original_torch_save(
        obj,
        f,
        *save_args,
        **save_kwargs,
    )

    try:
        p = Path(f)
    except TypeError:
        return result

    if p.name != "checkpoint.pt":
        return result

    if not p.is_absolute():
        p = (
            Path.cwd()
            / p
        )

    p = p.resolve()

    if not p.exists():
        raise RuntimeError(
            f"torch.save returned but "
            f"{p} does not exist"
        )

    if staged_ckpt.is_symlink():
        staged_ckpt.unlink()

    staged_ckpt.symlink_to(
        p
    )

    captured.append(
        str(p)
    )

    print(
        "[C18 CHECKPOINT CAPTURE]",
        p,
        "->",
        staged_ckpt,
        flush=True,
    )

    return result


torch.save = captured_save


print(
    "============================================================"
)
print(
    "C18 TRAIN V3"
)
print(
    "============================================================"
)
print(
    "trainer =",
    target,
)
print(
    "branch  =",
    args.branch,
)
print(
    "budget  =",
    args.budget,
)
print(
    "seed    =",
    args.seed,
)
print(
    "steps   =",
    args.steps,
)
print(
    "argv    =",
    argv,
)
print(
    "stage   =",
    staged_ckpt,
)
print(
    "============================================================",
    flush=True,
)


sys.argv = [
    str(target),
    *argv,
]


runpy.run_path(
    str(target),
    run_name="__main__",
)


# ============================================================
# Hard post-condition
# ============================================================

if not captured:
    raise RuntimeError(
        "Trainer completed but no "
        "torch.save(...checkpoint.pt) "
        "was observed."
    )


if not staged_ckpt.exists():
    raise RuntimeError(
        f"Staged checkpoint missing: "
        f"{staged_ckpt}"
    )


manifest = {
    "branch":
        args.branch,

    "budget":
        args.budget,

    "seed":
        args.seed,

    "steps":
        args.steps,

    "source_checkpoint":
        captured[-1],

    "staged_checkpoint":
        str(staged_ckpt),
}


(
    stage_dir
    / "checkpoint_source.json"
).write_text(
    json.dumps(
        manifest,
        indent=2,
    )
    + "\n"
)


print()
print(
    "C18 CHECKPOINT STAGING: PASS"
)
print(
    "source =",
    captured[-1],
)
print(
    "stage  =",
    staged_ckpt,
)
