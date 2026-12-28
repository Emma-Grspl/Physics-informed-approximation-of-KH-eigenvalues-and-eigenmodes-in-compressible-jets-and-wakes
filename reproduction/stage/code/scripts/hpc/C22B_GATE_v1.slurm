#!/bin/bash
#SBATCH --job-name=C22B_GATE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --output=results/logs/C22B_GATE_%j.out
#SBATCH --error=results/logs/C22B_GATE_%j.err

set -euo pipefail

cd "$WORK/Part_III"

python - "$C22B_SMOKE_JOBID" <<'PY'
from pathlib import Path
import math
import re
import sys

job_id = sys.argv[1]

values = {}

for i, weight in enumerate((3, 6)):
    path = Path(
        f"results/logs/C22B_SMOKE_{job_id}_{i}.out"
    )
    text = path.read_text()

    if f"C22B SMOKE PASS: w_cr={weight}" not in text:
        raise RuntimeError(f"Smoke incomplete: {path}")

    registered = re.findall(
        r'"cr_anchor"\s*:\s*([0-9.eE+-]+)',
        text
    )

    if not registered:
        raise RuntimeError(
            f"Missing cr_anchor weight in {path}"
        )

    actual = float(registered[-1])

    if not math.isclose(actual, weight):
        raise RuntimeError(
            f"w_cr={weight}: recorded weight is {actual}"
        )

    m = re.search(
        r'B step=\s*1\s*\|[^\n]*?'
        r'\btotal=([0-9.eE+-]+)',
        text
    )

    if not m:
        raise RuntimeError(
            f"Missing initial total loss: {path}"
        )

    values[weight] = float(m.group(1))

print("Initial total losses:", values)

if not all(math.isfinite(v) for v in values.values()):
    raise RuntimeError("Non-finite initial loss")

if abs(values[6] - values[3]) < 1e-5:
    raise RuntimeError(
        "Changing w_cr has no detectable numerical effect "
        "on the initial loss. Stopping the campaign."
    )

print("C22B NUMERICAL WEIGHT GATE: PASS")
PY
