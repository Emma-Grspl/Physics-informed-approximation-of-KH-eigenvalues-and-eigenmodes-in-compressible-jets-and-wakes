#!/usr/bin/env python3

from pathlib import Path
import argparse
import runpy
import sys


ROOT = Path(__file__).resolve().parents[3]

TARGET = (
    ROOT
    / "code/scripts/learning"
    / "c20b_train_B_targeted_v2.py"
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--budget",
    type=int,
    required=True,
    choices=[24, 28, 32],
)

parser.add_argument(
    "--seed",
    type=int,
    required=True,
)

parser.add_argument(
    "--steps",
    type=int,
    default=10000,
)

args = parser.parse_args()


# ------------------------------------------------------------
# The copied historical B trainer still has its old argparse
# choices. Override ONLY the --budget choices at runtime.
# ------------------------------------------------------------

original_add_argument = (
    argparse._ActionsContainer.add_argument
)


def patched_add_argument(
    self,
    *option_strings,
    **kwargs,
):

    if "--budget" in option_strings:
        kwargs["choices"] = [
            24,
            28,
            32,
        ]

    return original_add_argument(
        self,
        *option_strings,
        **kwargs,
    )


argparse._ActionsContainer.add_argument = (
    patched_add_argument
)


sys.path.insert(
    0,
    str(ROOT),
)


sys.argv = [
    str(TARGET),
    "--branch",
    "B",
    "--budget",
    str(args.budget),
    "--seed",
    str(args.seed),
    "--steps",
    str(args.steps),
]


print(
    "============================================================"
)

print(
    "C20B TRAIN WRAPPER V2"
)

print(
    "============================================================"
)

print(
    "trainer =",
    TARGET,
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
    sys.argv[1:],
)

print(
    "============================================================"
)


runpy.run_path(
    str(TARGET),
    run_name="__main__",
)
