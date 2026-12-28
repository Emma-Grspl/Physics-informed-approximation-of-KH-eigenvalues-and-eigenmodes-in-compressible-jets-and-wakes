#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

R = Path("results/learning/global_pinn")
OUT = R / "C29W_ANCHOR_GENERALIZATION_V1"
OUT.mkdir(parents=True, exist_ok=True)

a = pd.read_csv(
    "assets/anchors/C12d/C12D_ANCHORS_A_N030.csv"
)
anchors = set(a.global_index.astype(int))
assert len(anchors) == 30

rows = []
coverage = None

for seed in (12345, 23456, 34567):
    base = f"A_N030_seed{seed}_steps10000"

    paths = {
        "C28S_wmode0500":
            R / "C28S_WREL0200_MODAL_V1"
            / base / "pointwise.csv",
        "C29W_wmode1000":
            R / "C29W_WMODE1000_MODAL_V1"
            / base / "pointwise.csv",
        "C29W_wmode2000":
            R / "C29W_WMODE2000_MODAL_V1"
            / base / "pointwise.csv",
    }

    reference_ids = None

    for model, path in paths.items():
        x = pd.read_csv(path)

        assert len(x) == 3809
        assert x.global_index.is_unique
        assert x.p_rel_l2.notna().all()

        current_ids = set(x.global_index.astype(int))
        if reference_ids is None:
            reference_ids = current_ids
        else:
            assert current_ids == reference_ids

        x["is_anchor"] = x.global_index.isin(anchors)

        low = (
            (x.Mach <= .35)
            & x.alpha.between(.02, .12)
        )
        high = (
            x.Mach.between(1.55, 1.90)
            & x.alpha.between(1.00, 1.20)
        )

        x["region"] = np.select(
            [low, high],
            ["LOW_MACH", "HIGH_MACH"],
            default="OTHER"
        )

        if seed == 12345 and model == "C28S_wmode0500":
            coverage = x.loc[x.is_anchor, [
                "global_index", "Mach", "alpha", "region"
            ]].sort_values(["Mach", "alpha"]).copy()

        for split, subset in (
            ("ANCHORS", x.loc[x.is_anchor]),
            ("HOLDOUT", x.loc[~x.is_anchor]),
        ):
            for region in (
                "ALL", "LOW_MACH", "HIGH_MACH", "OTHER"
            ):
                q = (
                    subset if region == "ALL"
                    else subset.loc[subset.region == region]
                )

                rows.append({
                    "seed": seed,
                    "model": model,
                    "split": split,
                    "region": region,
                    "n": len(q),
                    "modal_mean_pct": (
                        100 * q.p_rel_l2.mean()
                        if len(q) else np.nan
                    ),
                    "modal_max_pct": (
                        100 * q.p_rel_l2.max()
                        if len(q) else np.nan
                    ),
                    "n_modal_ge7": int(
                        (q.p_rel_l2 >= .07).sum()
                    ),
                })

report = pd.DataFrame(rows)
assert coverage is not None and len(coverage) == 30

def write_once(name, frame):
    path = OUT / name
    content = frame.to_csv(index=False)
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(
                f"Refusing to overwrite: {path}"
            )
    else:
        path.write_text(content)

write_once("GENERALIZATION.csv", report)
write_once("ANCHOR_COVERAGE.csv", coverage)

pd.set_option("display.width", 200)

print("\n========== ANCHOR COVERAGE ==========")
print(coverage.to_string(index=False))

print("\n========== ANCHOR COUNTS BY REGION ==========")
print(coverage.groupby("region").size().to_string())

print("\n========== ANCHORS VS HOLDOUT ==========")
q = report.loc[report.region == "ALL"]

print(q[[
    "seed", "model", "split", "n",
    "modal_mean_pct", "modal_max_pct",
    "n_modal_ge7"
]].to_string(
    index=False,
    float_format=lambda z: f"{z:.6f}"
))

print("\n========== TWO PROBLEM REGIONS ==========")
q = report.loc[
    report.region.isin(["LOW_MACH", "HIGH_MACH"])
]

print(q[[
    "seed", "model", "split", "region", "n",
    "modal_mean_pct", "modal_max_pct",
    "n_modal_ge7"
]].to_string(
    index=False,
    float_format=lambda z: f"{z:.6f}"
))

print("\nC29-W ANCHOR GENERALIZATION: PASS")
print("Output:", OUT)
