#!/usr/bin/env python3

from pathlib import Path
import argparse
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True)
p.add_argument("--steps", type=int, default=10000)
args = p.parse_args()

original = argparse._ActionsContainer.add_argument

def patched(self, *names, **kwargs):
    if "--budget" in names:
        kwargs["choices"] = [34]
    return original(self, *names, **kwargs)

argparse._ActionsContainer.add_argument = patched

target = ROOT / "code/scripts/learning/c25a_train_v1.py"

sys.path.insert(0, str(ROOT))

sys.argv = [
    str(target),
    "--branch", "B",
    "--budget", "34",
    "--seed", str(args.seed),
    "--steps", str(args.steps),
]

runpy.run_path(str(target), run_name="__main__")
