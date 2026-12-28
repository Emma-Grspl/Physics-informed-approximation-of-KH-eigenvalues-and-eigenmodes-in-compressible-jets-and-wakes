#!/usr/bin/env python3

import argparse
import runpy
import sys
from pathlib import Path


ROOT = Path(
    __file__
).resolve().parents[3]

TARGET = (
    ROOT
    / "code/scripts/learning"
    / "c18_strict_full_domain_audit.py"
)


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


if not TARGET.exists():
    raise FileNotFoundError(
        TARGET
    )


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
    str(TARGET),

    "--branch",
    args.branch,

    "--budget",
    str(args.budget),

    "--seed",
    str(args.seed),

    "--steps",
    str(args.steps),
]


runpy.run_path(
    str(TARGET),
    run_name="__main__",
)
