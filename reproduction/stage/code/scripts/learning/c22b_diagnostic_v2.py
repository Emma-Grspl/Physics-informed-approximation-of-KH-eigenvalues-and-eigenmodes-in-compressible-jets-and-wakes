from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("results/learning/global_pinn")
OUT = ROOT / "C22B_weight_v1_sweep"
OUT.mkdir(parents=True, exist_ok=True)

rows = []
worst = []
regressions = []

def load(weight, seed):
    run = f"B_N028_seed{seed}_steps10000"
    path = (
        ROOT
        / f"C22B_wcr{weight:02d}_v1_audit"
        / run
        / "pointwise.csv"
    )

    x = pd.read_csv(path).copy()

    assert len(x) == 5403
    assert x.global_index.is_unique

    x["ec"] = np.hypot(
        x.cr_pred - x.cr_ref,
        x.ci_pred - x.ci_ref
    ) / np.maximum(
        np.hypot(x.cr_ref, x.ci_ref),
        1e-15
    )

    return x.set_index("global_index").sort_index()

for seed in (12345, 23456, 34567):

    x3 = load(3, seed)
    x6 = load(6, seed)

    assert x3.index.equals(x6.index)

    for weight, x in ((3, x3), (6, x6)):

        regions = {
            "full": np.ones(len(x), dtype=bool),

            "alpha_0p60_0p75":
                x.alpha.between(.60, .75),

            "alpha_ge_0p90":
                x.alpha >= .90,

            "other":
                ~x.alpha.between(.60, .75)
                & (x.alpha < .90),
        }

        for name, mask in regions.items():
            z = x.loc[mask]
            neg = z.loc[z.ci_pred < 0, "ci_pred"]

            rows.append({
                "w_cr": weight,
                "seed": seed,
                "region": name,
                "n": len(z),
                "ec_mean": z.ec.mean(),
                "ec_max": z.ec.max(),
                "cr_mae": abs(
                    z.cr_pred - z.cr_ref
                ).mean(),
                "mode_l2_mean": z.p_rel_l2.mean(),
                "mode_l2_max": z.p_rel_l2.max(),
                "overlap_min": z.overlap.min(),
                "n_mode_l2_gt_0p2":
                    int((z.p_rel_l2 > .2).sum()),
                "n_overlap_lt_0p98":
                    int((z.overlap < .98).sum()),
                "n_ci_negative": len(neg),
                "ci_negative_min":
                    neg.min() if len(neg) else 0.0,
                "n_ci_below_minus_1e3":
                    int((z.ci_pred < -.001).sum()),
                "n_ci_below_minus_1e2":
                    int((z.ci_pred < -.01).sum()),
            })

        z = x.nlargest(15, "ec").copy()
        z["w_cr"] = weight
        z["seed"] = seed
        worst.append(z.reset_index())

    z = x6[[
        "Mach", "alpha", "cr_ref", "ci_ref",
        "cr_pred", "ci_pred", "ec",
        "p_rel_l2", "overlap"
    ]].copy()

    z["ec_w3"] = x3.ec
    z["delta_ec_w6_minus_w3"] = (
        x6.ec - x3.ec
    )
    z["seed"] = seed

    regressions.append(
        z.reset_index().nlargest(
            15,
            "delta_ec_w6_minus_w3"
        )
    )

summary = pd.DataFrame(rows)
worst = pd.concat(worst, ignore_index=True)
regressions = pd.concat(
    regressions,
    ignore_index=True
)

summary.to_csv(
    OUT / "C22B_V2_REGION_DIAGNOSTIC.csv",
    index=False
)

worst.to_csv(
    OUT / "C22B_V2_WORST_POINTS.csv",
    index=False
)

regressions.to_csv(
    OUT / "C22B_V2_W6_REGRESSIONS.csv",
    index=False
)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)

print("\n========== DIAGNOSTIC BY REGION ==========")
print(
    summary.to_string(
        index=False,
        float_format=lambda v: f"{v:.6f}"
    )
)

print("\n========== WORST SPECTRAL POINTS ==========")
print(
    worst[
        [
            "w_cr", "seed",
            "global_index", "Mach", "alpha",
            "ec", "cr_ref", "cr_pred",
            "ci_ref", "ci_pred",
            "p_rel_l2", "overlap"
        ]
    ].to_string(
        index=False,
        float_format=lambda v: f"{v:.6f}"
    )
)

print("\n========== WORST W6 REGRESSIONS ==========")
print(
    regressions[
        [
            "seed", "global_index",
            "Mach", "alpha",
            "ec_w3", "ec",
            "delta_ec_w6_minus_w3",
            "p_rel_l2", "overlap"
        ]
    ].to_string(
        index=False,
        float_format=lambda v: f"{v:.6f}"
    )
)

print("\nC22B V2 DIAGNOSTIC: PASS")
