#!/bin/bash
#SBATCH --job-name=C23B_GATE
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --output=results/logs/C23B_GATE_%j.out
#SBATCH --error=results/logs/C23B_GATE_%j.err

set -euo pipefail

cd "$WORK/Part_III"

python - "$C23B_SMOKE_JOBID" <<'PY'
from pathlib import Path
import math
import re
import sys

job = sys.argv[1]
values = {}

for i, (wcr, wneg) in enumerate(
    [(3,100), (3,1000), (6,100), (6,1000)]
):

    name = f"wcr{wcr:02d}_wneg{wneg:04d}"
    path = Path(
        f"results/logs/C23B_SMOKE_{job}_{i}.out"
    )

    text = path.read_text()

    if f"C23B SMOKE PASS: {name}" not in text:
        raise RuntimeError(f"Smoke did not pass: {name}")

    cr = re.findall(
        r'"cr_anchor"\s*:\s*([0-9.eE+-]+)',
        text,
    )
    neg = re.findall(
        r'"ci_negative"\s*:\s*([0-9.eE+-]+)',
        text,
    )

    if not cr or not neg:
        raise RuntimeError(
            f"Missing weight metadata: {name}"
        )

    if not math.isclose(float(cr[-1]), wcr):
        raise RuntimeError(
            f"Wrong cr weight: {name}"
        )

    if not math.isclose(float(neg[-1]), wneg):
        raise RuntimeError(
            f"Wrong negative weight: {name}"
        )

    row = re.search(
        r'B step=\s*1\s*\|([^\n]+)',
        text,
    )

    if not row:
        raise RuntimeError(
            f"Missing first training step: {name}"
        )

    segment = row.group(1)

    def metric(key):
        m = re.search(
            rf'\b{key}=([0-9.eE+-]+)',
            segment,
        )
        if not m:
            raise RuntimeError(
                f"Missing {key}: {name}"
            )
        return float(m.group(1))

    values[(wcr,wneg)] = (
        metric("total"),
        metric("neg"),
    )

for wcr in (3,6):
    total100, neg100 = values[(wcr,100)]
    total1000, neg1000 = values[(wcr,1000)]

    if not math.isclose(
        neg100,
        neg1000,
        rel_tol=1e-10,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            f"First forward pass differs for w_cr={wcr}"
        )

    actual = total1000 - total100
    expected = 900 * neg100

    if actual <= 1e-5:
        raise RuntimeError(
            f"Negative weight had no measurable effect: "
            f"w_cr={wcr}"
        )

    if not math.isclose(
        actual,
        expected,
        rel_tol=0.01,
        abs_tol=1e-3,
    ):
        raise RuntimeError(
            f"Loss difference inconsistent with w_neg: "
            f"w_cr={wcr}, "
            f"actual={actual}, expected={expected}"
        )

    print(
        f"w_cr={wcr}: "
        f"delta_loss={actual:.7g}, "
        f"expected={expected:.7g}: PASS"
    )

print("C23B NUMERICAL GATE: PASS")
PY
