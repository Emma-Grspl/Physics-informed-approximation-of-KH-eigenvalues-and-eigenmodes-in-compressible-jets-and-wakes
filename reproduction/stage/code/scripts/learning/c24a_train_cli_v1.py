#!/usr/bin/env python3

from pathlib import Path
import argparse
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--steps", type=int, default=10000)
args = parser.parse_args()

original = argparse._ActionsContainer.add_argument

def patched(self, *names, **kwargs):
    if "--budget" in names:
        kwargs["choices"] = [28]
    return original(self, *names, **kwargs)

argparse._ActionsContainer.add_argument = patched

target = (
    ROOT / "code/scripts/learning/c24a_train_v1.py"
)

sys.path.insert(0, str(ROOT))

sys.argv = [
    str(target),
    "--branch", "B",
    "--budget", "28",
    "--seed", str(args.seed),
    "--steps", str(args.steps),
]

print("C24A TRAINER:", target)
print("SEED:", args.seed)
print("STEPS:", args.steps)

runpy.run_path(str(target), run_name="__main__")
