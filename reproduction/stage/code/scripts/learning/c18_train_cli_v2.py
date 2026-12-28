#!/usr/bin/env python3

import argparse
import runpy
import subprocess
import sys
from pathlib import Path


ROOT = Path(
    __file__
).resolve().parents[3]

SCRIPTS = (
    ROOT
    / "code/scripts/learning"
)


wrapper = argparse.ArgumentParser()

wrapper.add_argument(
    "--branch",
    required=True,
    choices=["A", "B"],
)

wrapper.add_argument(
    "--budget",
    required=True,
    type=int,
)

wrapper.add_argument(
    "--seed",
    required=True,
    type=int,
)

wrapper.add_argument(
    "--steps",
    required=True,
    type=int,
)

args = wrapper.parse_args()


target = (
    SCRIPTS
    / (
        "c18_train_A_strict.py"
        if args.branch == "A"
        else "c18_train_B_strict.py"
    )
)


if not target.exists():
    raise FileNotFoundError(
        target
    )


# ------------------------------------------------------------
# Read the REAL CLI of the copied trainer.
# ------------------------------------------------------------

help_result = subprocess.run(
    [
        sys.executable,
        str(target),
        "--help",
    ],
    cwd=ROOT,
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)

help_text = help_result.stdout

if help_result.returncode != 0:
    raise RuntimeError(
        f"Cannot inspect {target}\n"
        f"{help_text}"
    )


print(
    "============================================================"
)
print(
    "C18 TRAIN WRAPPER V2"
)
print(
    "============================================================"
)
print(
    "target =",
    target,
)
print(
    "branch =",
    args.branch,
)
print(
    "budget =",
    args.budget,
)
print(
    "seed   =",
    args.seed,
)
print(
    "steps  =",
    args.steps,
)


# ------------------------------------------------------------
# Build args from what the trainer ACTUALLY accepts.
# ------------------------------------------------------------

target_args = []


if "--branch" in help_text:

    target_args += [
        "--branch",
        args.branch,
    ]


if "--budget" not in help_text:
    raise RuntimeError(
        f"{target} has no --budget argument"
    )

target_args += [
    "--budget",
    str(args.budget),
]


if "--seed" in help_text:

    target_args += [
        "--seed",
        str(args.seed),
    ]


if "--steps" in help_text:

    target_args += [
        "--steps",
        str(args.steps),
    ]


if "--core-scale" in help_text:

    if args.branch != "A":
        raise RuntimeError(
            "B trainer unexpectedly exposes "
            "--core-scale; refusing to guess."
        )

    target_args += [
        "--core-scale",
        "1.0",
    ]


if "--device" in help_text:

    target_args += [
        "--device",
        "cuda",
    ]


print(
    "argv   =",
    [str(target), *target_args],
    flush=True,
)


# ------------------------------------------------------------
# Remove ONLY the obsolete choices constraint on --budget.
#
# This leaves every other argparse validation untouched.
# ------------------------------------------------------------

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


sys.argv = [
    str(target),
    *target_args,
]


runpy.run_path(
    str(target),
    run_name="__main__",
)
