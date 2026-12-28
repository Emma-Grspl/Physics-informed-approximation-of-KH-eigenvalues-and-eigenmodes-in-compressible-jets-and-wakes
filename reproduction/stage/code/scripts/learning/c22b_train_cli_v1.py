#!/usr/bin/env python3
from pathlib import Path
import argparse
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]

parser = argparse.ArgumentParser()
parser.add_argument("--budget", type=int, required=True,
                    choices=[20, 28])
parser.add_argument("--w-cr", type=int, required=True,
                    choices=[3, 6])
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--steps", type=int, default=10000)
args = parser.parse_args()

# The frozen trainer's historical argparse choices remain
# restricted to the original anchor budgets.
original = argparse._ActionsContainer.add_argument

def patched(self, *names, **kwargs):
    if "--budget" in names:
        kwargs["choices"] = [20, 28]
    return original(self, *names, **kwargs)

argparse._ActionsContainer.add_argument = patched

target = (
    ROOT / "code/scripts/learning"
    / f"c22b_wcr{args.w_cr:02d}_train_v1.py"
)

sys.path.insert(0, str(ROOT))
sys.argv = [
    str(target),
    "--branch", "B",
    "--budget", str(args.budget),
    "--seed", str(args.seed),
    "--steps", str(args.steps),
]

print("C22B TRAIN WRAPPER")
print("trainer =", target)
print("w_cr =", args.w_cr)
print("budget =", args.budget)
print("seed =", args.seed)
print("steps =", args.steps)

runpy.run_path(
    str(target),
    run_name="__main__",
)
