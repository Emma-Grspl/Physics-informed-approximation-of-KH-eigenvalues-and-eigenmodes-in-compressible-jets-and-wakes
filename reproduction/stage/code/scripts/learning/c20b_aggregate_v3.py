#!/usr/bin/env python3

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("results/learning/global_pinn")
NEW = ROOT / "C20B_targeted_v2_audit"
OLD = ROOT / "C18_strict_audit_v3"
OUT = ROOT / "C20B_targeted_v2_sweep"
ANCHORS = Path("assets/anchors")

SEEDS = [12345, 23456, 34567]
BUDGETS = [20, 24, 28, 32]

GATES = {
    "spectral_mean": 0.02,
    "spectral_max": 0.05,
    "p_mean": 0.114500,
    "p_p95": 0.198526,
    "p_max": 0.283094,
    "overlap_min": 0.979908,
}

def anchor_ids(budget):
    folder = (
        ANCHORS / "C18_strict"
        if budget == 20
        else ANCHORS / "C20B_targeted_v2"
    )
    path = folder / f"C12D_ANCHORS_B_N{budget:03d}.csv"
    x = pd.read_csv(path)
    assert len(x) == budget, (path, len(x))
    return set(x.global_index.astype(int))

ids = {b: anchor_ids(b) for b in BUDGETS}
common_ids = ids[32]
old_ids = ids[20]

assert len(common_ids) == 32
assert old_ids.issubset(ids[24])
assert ids[24].issubset(ids[28])
assert ids[28].issubset(ids[32])

def load(budget, seed):
    run = f"B_N{budget:03d}_seed{seed}_steps10000"
    folder = OLD if budget == 20 else NEW
    path = folder / run / "pointwise.csv"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing completed audit: {path}"
        )

    df = pd.read_csv(path, low_memory=False)

    required = [
        "global_index", "Mach", "alpha",
        "cr_ref", "ci_ref", "cr_pred", "ci_pred",
        "p_rel_l2", "overlap"
    ]
    assert set(required).issubset(df.columns), path
    assert len(df) == 5403, (path, len(df))
    assert df.global_index.is_unique, path
    assert not df[required].isna().any().any(), path

    df["global_index"] = df.global_index.astype(int)
    df["cr_abs"] = abs(df.cr_pred - df.cr_ref)
    df["ci_abs"] = abs(df.ci_pred - df.ci_ref)

    df["dc_abs"] = np.hypot(
        df.cr_pred - df.cr_ref,
        df.ci_pred - df.ci_ref
    )

    cref = np.hypot(df.cr_ref, df.ci_ref)

    df["ec"] = df.dc_abs / np.maximum(cref, 1e-15)
    return df

def metrics(df):
    if df.empty:
        return None

    worst = df.loc[df.ec.idxmax()]

    return {
        "n": len(df),
        "spectral_mean": float(df.ec.mean()),
        "spectral_p95": float(df.ec.quantile(.95)),
        "spectral_max": float(df.ec.max()),
        "n_spectral_ge_5pct": int((df.ec >= .05).sum()),
        "cr_mae": float(df.cr_abs.mean()),
        "cr_max": float(df.cr_abs.max()),
        "ci_mae": float(df.ci_abs.mean()),
        "ci_max": float(df.ci_abs.max()),
        "p_mean": float(df.p_rel_l2.mean()),
        "p_p95": float(df.p_rel_l2.quantile(.95)),
        "p_max": float(df.p_rel_l2.max()),
        "overlap_min": float(df.overlap.min()),
        "n_ci_negative": int((df.ci_pred < 0).sum()),
        "worst_M": float(worst.Mach),
        "worst_alpha": float(worst.alpha),
        "worst_global_index": int(worst.global_index),
    }

records = []
region_records = []

for budget in BUDGETS:
    for seed in SEEDS:
        df = load(budget, seed)

        target = (
            df.Mach.between(.25, .55)
            & (df.alpha >= .90)
        )

        is_current_anchor = df.global_index.isin(ids[budget])
        is_common_anchor = df.global_index.isin(common_ids)
        is_new_anchor = df.global_index.isin(ids[budget] - old_ids)

        regions = {
            "full": np.ones(len(df), dtype=bool),
            "common_holdout": ~is_common_anchor,
            "target_all": target,
            "target_common_holdout": target & ~is_common_anchor,
            "target_unseen_for_run": target & ~is_current_anchor,
            "target_new_anchors": target & is_new_anchor,
        }

        full = metrics(df)
        failures = []

        for key in ("spectral_mean", "spectral_max"):
            if full[key] >= GATES[key]:
                failures.append(key)

        for key in ("p_mean", "p_p95", "p_max"):
            if full[key] > GATES[key]:
                failures.append(key)

        if full["overlap_min"] < GATES["overlap_min"]:
            failures.append("overlap_min")

        records.append({
            "budget": budget,
            "seed": seed,
            **full,
            "pass": len(failures) == 0,
            "failures": ",".join(failures)
        })

        for name, mask in regions.items():
            result = metrics(df.loc[mask])
            if result is not None:
                region_records.append({
                    "budget": budget,
                    "seed": seed,
                    "region": name,
                    **result
                })

per_seed = pd.DataFrame(records)
regions = pd.DataFrame(region_records)

per_seed.to_csv(
    OUT / "C20B_V3_PER_SEED.csv",
    index=False
)
regions.to_csv(
    OUT / "C20B_V3_REGIONS.csv",
    index=False
)

# Comparaison appariée avec la même seed B20.
baseline = regions.loc[
    regions.budget == 20,
    [
        "seed", "region",
        "spectral_mean", "spectral_max",
        "cr_mae", "cr_max", "p_mean", "overlap_min"
    ]
]

comparisons = regions.loc[regions.budget > 20].merge(
    baseline,
    on=["seed", "region"],
    suffixes=("", "_B20"),
    validate="many_to_one"
)

for column in (
    "spectral_mean", "spectral_max",
    "cr_mae", "cr_max", "p_mean", "overlap_min"
):
    comparisons["delta_" + column] = (
        comparisons[column] - comparisons[column + "_B20"]
    )

comparisons.to_csv(
    OUT / "C20B_V3_VS_B20.csv",
    index=False
)

budget_rows = []
for budget, g in per_seed.groupby("budget"):
    budget_rows.append({
        "budget": int(budget),
        "n_pass": int(g["pass"].sum()),
        "robust_pass": bool(g["pass"].all()),
        "worst_spectral_mean": float(g.spectral_mean.max()),
        "worst_spectral_max": float(g.spectral_max.max()),
        "worst_cr_mae": float(g.cr_mae.max()),
        "worst_cr_max": float(g.cr_max.max()),
        "worst_p_mean": float(g.p_mean.max()),
        "worst_p_max": float(g.p_max.max()),
        "worst_overlap_min": float(g.overlap_min.min()),
    })

by_budget = pd.DataFrame(budget_rows)

by_budget.to_csv(
    OUT / "C20B_V3_BY_BUDGET.csv",
    index=False
)

passed = by_budget[
    (by_budget.budget > 20) & by_budget.robust_pass
]

selected = (
    int(passed.budget.min())
    if len(passed)
    else None
)

decision = {
    "selected_B_budget": selected,
    "criterion": "mean(Ec)<2%, max(Ec)<5%, frozen B modal gates, 3/3 seeds",
    "baseline": "C18 B20",
    "common_holdout_excludes": sorted(common_ids),
    "note": (
        "Targeted anchors selected using C18 errors; "
        "common holdout excludes all B32 training anchors."
    )
}

(OUT / "C20B_V3_DECISION.json").write_text(
    json.dumps(decision, indent=2) + "\n"
)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

print("\n========== GLOBAL PER SEED ==========")
print(
    per_seed[
        [
            "budget", "seed", "spectral_mean",
            "spectral_max", "cr_mae", "cr_max",
            "ci_mae", "p_mean", "p_p95", "p_max",
            "overlap_min", "pass", "failures"
        ]
    ].to_string(index=False)
)

print("\n========== TARGET COMMON HOLDOUT ==========")
print(
    regions.loc[
        regions.region == "target_common_holdout",
        [
            "budget", "seed", "n",
            "spectral_mean", "spectral_max",
            "cr_mae", "cr_max",
            "p_mean", "overlap_min"
        ]
    ].to_string(index=False)
)

print("\n========== GLOBAL ROBUST VERDICT ==========")
print(by_budget.to_string(index=False))

print("\nSELECTED B =", selected)
print("\nC20B AGGREGATION: PASS")
