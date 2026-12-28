#!/bin/bash
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

"$PYTHON" -u -B - <<'PY'
import importlib.util
import json
import os
from pathlib import Path
import numpy as np

kit = Path(os.environ["KIT"])
out = Path(os.environ["OUT"])

spec = importlib.util.spec_from_file_location("p3_diagnostic", kit / "bench.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)

plan, plan_sha = b.plan(out)
ctx = b.context(neural=True, shooting=True)
train = b.training(out)
models = {}
results = []

path = out / "expected" / "0153.npz"
b.verify(path, plan["expected_modes"]["153"])

with np.load(path, allow_pickle=False) as archive:
    arrays = {k: archive[k] for k in archive.files}

print("ENVIRONMENT", json.dumps(ctx.environment, sort_keys=True), flush=True)

for j, i in enumerate(plan["shooting_tasks"][153]):
    expected = plan["archived"][str(i)]
    r = expected["input"]
    key = b.model_key(r)

    if key not in models:
        rec = next(
            x for x in plan["models"]
            if x["model"] == r["model"] and x["seed"] == r["seed"]
        )
        models[key], _, _ = b.load(rec, plan, ctx)

    actual_seed, _ = b.seed(r, train, models, ctx)
    frozen_seed = complex(r["seed_cr"], r["seed_ci"])

    for label, seed in [
        ("REGENERATED_SEED", actual_seed),
        ("FROZEN_SEED", frozen_seed),
    ]:
        inp = dict(r, seed_cr=seed.real, seed_ci=seed.imag)
        result = ctx.s.case(ctx.sr, inp)
        row, cert, raw, extra = result

        old = expected["shoot"]
        oldcert = expected["cert"]
        raw_delta = None
        certified_delta = None
        mode_deltas = {}

        if row["root_accepted"] and old["root_accepted"]:
            raw_delta = abs(
                complex(row["cr_pred"], row["ci_pred"])
                - complex(old["cr_pred"], old["ci_pred"])
            )

        current_ok = cert["original_certified"] or cert["refined_certified"]
        old_ok = oldcert["original_certified"] or oldcert["refined_certified"]

        if current_ok and old_ok:
            current_c = (
                complex(cert["refined_cr"], cert["refined_ci"])
                if cert["refined_certified"]
                else complex(row["cr_pred"], row["ci_pred"])
            )
            old_c = (
                complex(oldcert["refined_cr"], oldcert["refined_ci"])
                if oldcert["refined_certified"]
                else complex(old["cr_pred"], old["ci_pred"])
            )
            certified_delta = abs(current_c - old_c)

            for name in ("p", "q"):
                mode_deltas[name] = float(
                    np.linalg.norm(extra[name] - arrays[name][j])
                    / max(np.linalg.norm(arrays[name][j]), 1e-30)
                )

        try:
            b.compare_shooting(result, expected, arrays, j)
            replay = "PASS"
        except RuntimeError as exc:
            replay = str(exc)

        record = dict(
            attempt_id=i,
            sample_id=r["sample_id"],
            trial=label,
            seed_delta=abs(actual_seed - frozen_seed),
            seed_cr_hex=seed.real.hex(),
            seed_ci_hex=seed.imag.hex(),
            raw_cr=row["cr_pred"],
            raw_ci=row["ci_pred"],
            P2_raw_cr=old["cr_pred"],
            P2_raw_ci=old["ci_pred"],
            raw_root_delta=raw_delta,
            certification=cert["status"],
            P2_certification=oldcert["status"],
            certified_root_delta=certified_delta,
            certified_mode_relative_deltas=mode_deltas,
            replay_check=replay,
        )
        results.append(record)
        print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)

destination = out / "diagnostics" / (
    "task153_" + os.environ["SLURM_JOB_ID"] + ".json"
)
destination.write_text(json.dumps({
    "plan_sha256": plan_sha,
    "environment": ctx.environment,
    "results": results,
}, indent=2, allow_nan=False) + "\n")

print("P3_TASK153_DIAGNOSTIC_COMPLETE", destination, flush=True)
PY
