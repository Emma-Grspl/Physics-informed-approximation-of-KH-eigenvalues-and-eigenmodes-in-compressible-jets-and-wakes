#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

R = Path("results/learning/global_pinn")
OUT = R / "C28S_MODAL_FAILURE_MAP_V1"
OUT.mkdir(parents=True, exist_ok=True)

anchors = pd.read_csv(
    "assets/anchors/C12d/C12D_ANCHORS_A_N030.csv"
)
anchor_ids = set(anchors.global_index.astype(int))

assert len(anchor_ids) == 30

summaries = []
failures = []
worst = []

for tag, weight in (("0050", .05), ("0200", .20)):
    for seed in (12345, 23456, 34567):
        base = f"A_N030_seed{seed}_steps10000"
        run = f"{base}_wrel{tag}"

        pm = (
            R / f"C28S_WREL{tag}_MODAL_V1"
            / base / "pointwise.csv"
        )
        ps = (
            R / "C28S_relative_v1_audit"
            / run / "pointwise.csv"
        )
        pb = (
            R / "C16_v5_full_domain_results"
            / base / "pointwise.csv"
        )

        m = pd.read_csv(pm).set_index("global_index")
        s = pd.read_csv(ps).set_index("global_index")
        b = pd.read_csv(pb).set_index("global_index")

        assert len(m) == len(s) == len(b) == 3809
        assert m.index.is_unique and s.index.is_unique
        assert set(m.index) == set(s.index) == set(b.index)

        h = m.loc[~m.index.isin(anchor_ids)].copy()
        assert len(h) == 3779

        h["spectral_error"] = s.loc[
            h.index, "spectral_rel_error"
        ]
        h["C16_modal_error"] = b.loc[
            h.index, "p_rel_l2"
        ]

        low = (
            (h.Mach <= .30)
            & h.alpha.between(.02, .12)
        )
        high = (
            h.Mach.between(1.55, 1.90)
            & h.alpha.between(1.0, 1.20)
        )

        h["region"] = np.select(
            [low, high],
            ["low_Mach", "high_Mach"],
            default="other",
        )

        bad = h.loc[h.p_rel_l2 >= .07].copy()
        bad["weight"] = weight
        bad["seed"] = seed
        bad["global_index"] = bad.index

        columns = [
            "weight", "seed", "global_index",
            "Mach", "alpha", "region",
            "C16_modal_error", "p_rel_l2",
            "overlap", "spectral_error",
        ]

        failures.append(bad[columns])
        worst.append(
            bad.nlargest(10, "p_rel_l2")[columns]
        )

        summaries.append({
            "weight": weight,
            "seed": seed,
            "modal_mean": h.p_rel_l2.mean(),
            "modal_max": h.p_rel_l2.max(),
            "n_modal_ge7": len(bad),
            "n_low_Mach": int(
                (bad.region == "low_Mach").sum()
            ),
            "n_high_Mach": int(
                (bad.region == "high_Mach").sum()
            ),
            "n_other": int(
                (bad.region == "other").sum()
            ),
            "max_spectral_at_modal_failures": (
                bad.spectral_error.max()
                if len(bad) else np.nan
            ),
        })

summary = pd.DataFrame(summaries)
failed = pd.concat(failures, ignore_index=True)
top = pd.concat(worst, ignore_index=True)

for name, df in (
    ("SUMMARY.csv", summary),
    ("ALL_MODAL_FAILURES.csv", failed),
    ("WORST_MODAL_POINTS.csv", top),
):
    p = OUT / name
    content = df.to_csv(index=False)

    if p.exists() and p.read_text() != content:
        raise RuntimeError(f"Refusing overwrite: {p}")

    if not p.exists():
        p.write_text(content)

print("\n========== C28-S MODAL REGIONS ==========")
print(summary.to_string(
    index=False,
    float_format=lambda x: f"{x:.7f}",
))

print("\n========== WORST POINTS PER MODEL ==========")
print(top.groupby(["weight", "seed"]).head(5).to_string(
    index=False,
    float_format=lambda x: f"{x:.7f}",
))

print("\n========== CANDIDATE 0.20 / 12345 ==========")
candidate = failed.loc[
    np.isclose(failed.weight, .20)
    & (failed.seed == 12345)
].sort_values("p_rel_l2", ascending=False)

print(candidate.to_string(
    index=False,
    float_format=lambda x: f"{x:.7f}",
))

print("\nC28-S MODAL FAILURE MAP: PASS")
print("Output:", OUT)
