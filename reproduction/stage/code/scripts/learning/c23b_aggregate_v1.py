#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("results/learning/global_pinn")
OUT = ROOT / "C23B_weight_v1_sweep"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (12345, 23456, 34567)
WCR = (3, 6)
WNEG = (1, 100, 1000)

ids28 = set(pd.read_csv(
    "assets/anchors/C20B_targeted_v2/C12D_ANCHORS_B_N028.csv"
).global_index.astype(int))

ids32 = set(pd.read_csv(
    "assets/anchors/C20B_targeted_v2/C12D_ANCHORS_B_N032.csv"
).global_index.astype(int))

assert ids28.issubset(ids32)

rows = []
worst = []
reference = None

def load(wcr, wneg, seed):
    if wneg == 1:
        folder = f"C22B_wcr{wcr:02d}_v1_audit"
    else:
        folder = (
            f"C23B_wcr{wcr:02d}_wneg{wneg:04d}_v1_audit"
        )

    run = f"B_N028_seed{seed}_steps10000"
    path = ROOT / folder / run / "pointwise.csv"

    if not path.is_file():
        raise FileNotFoundError(path)

    x = pd.read_csv(path, low_memory=False)

    required = [
        "global_index", "Mach", "alpha",
        "cr_ref", "ci_ref", "cr_pred", "ci_pred",
        "p_rel_l2", "overlap",
    ]

    missing = set(required) - set(x.columns)
    if missing:
        raise RuntimeError(f"{path}: missing {missing}")

    if len(x) != 5403 or not x.global_index.is_unique:
        raise RuntimeError(f"Invalid full-domain audit: {path}")

    x = x.set_index("global_index").sort_index()

    if not np.isfinite(x[required[1:]].to_numpy()).all():
        raise RuntimeError(f"Non-finite audit values: {path}")

    return x

for wcr in WCR:
    for wneg in WNEG:
        for seed in SEEDS:

            x = load(wcr, wneg, seed)

            ref = x[["Mach", "alpha", "cr_ref", "ci_ref"]]

            if reference is None:
                reference = ref.copy()
            else:
                if not x.index.equals(reference.index):
                    raise RuntimeError("Inconsistent global indices")
                if not np.allclose(
                    ref.to_numpy(),
                    reference.to_numpy(),
                    atol=1e-12,
                    rtol=0,
                ):
                    raise RuntimeError("Inconsistent reference values")

            x["ec"] = np.hypot(
                x.cr_pred - x.cr_ref,
                x.ci_pred - x.ci_ref,
            ) / np.maximum(
                np.hypot(x.cr_ref, x.ci_ref),
                1e-15,
            )

            target = (
                x.Mach.between(.25, .55)
                & (x.alpha >= .90)
                & ~x.index.isin(ids32)
            )

            assert int(target.sum()) == 43

            regions = {
                "full": np.ones(len(x), dtype=bool),
                "holdout_B28": ~x.index.isin(ids28),
                "target_43": target,
                "outside_target": ~(
                    x.Mach.between(.25, .55)
                    & (x.alpha >= .90)
                ),
            }

            for region, mask in regions.items():

                z = x.loc[mask]
                neg = z.loc[z.ci_pred < 0, "ci_pred"]

                rows.append({
                    "w_cr": wcr,
                    "w_neg": wneg,
                    "seed": seed,
                    "region": region,
                    "n": len(z),

                    "spectral_mean": z.ec.mean(),
                    "spectral_max": z.ec.max(),
                    "cr_mae": abs(
                        z.cr_pred - z.cr_ref
                    ).mean(),
                    "ci_mae": abs(
                        z.ci_pred - z.ci_ref
                    ).mean(),

                    "mode_mean": z.p_rel_l2.mean(),
                    "mode_p95": z.p_rel_l2.quantile(.95),
                    "mode_max": z.p_rel_l2.max(),
                    "overlap_min": z.overlap.min(),

                    "n_mode_gt_0p2":
                        int((z.p_rel_l2 > .2).sum()),

                    "n_negative": len(neg),
                    "fraction_negative":
                        len(neg) / len(z),
                    "ci_pred_min": z.ci_pred.min(),
                    "negative_abs_mean":
                        -neg.mean() if len(neg) else 0.0,
                    "n_below_minus_1e4":
                        int((z.ci_pred < -1e-4).sum()),
                    "n_below_minus_1e3":
                        int((z.ci_pred < -1e-3).sum()),
                    "n_below_minus_1e2":
                        int((z.ci_pred < -1e-2).sum()),
                })

            top = x.nlargest(10, "ec").copy()
            top["w_cr"] = wcr
            top["w_neg"] = wneg
            top["seed"] = seed
            worst.append(top.reset_index())

df = pd.DataFrame(rows)

full = df[df.region == "full"].copy()

# Research validation thresholds
full["spectral_pass"] = (
    (full.spectral_mean < .02)
    & (full.spectral_max < .05)
)

full["modal_pass"] = (
    (full.mode_mean <= .114500)
    & (full.mode_p95 <= .198526)
    & (full.mode_max <= .283094)
    & (full.overlap_min >= .979908)
)

# Strict physical positivity, and a separate
# diagnostic allowing only very small negatives.
full["strict_positivity"] = full.n_negative == 0
full["tolerant_positivity"] = (
    full.n_below_minus_1e4 == 0
)

full["complete_pass"] = (
    full.spectral_pass
    & full.modal_pass
    & full.strict_positivity
)

summary = full.groupby(
    ["w_cr", "w_neg"]
).agg(
    worst_spectral_mean=("spectral_mean", "max"),
    worst_spectral_max=("spectral_max", "max"),
    worst_cr_mae=("cr_mae", "max"),
    worst_ci_mae=("ci_mae", "max"),
    worst_mode_mean=("mode_mean", "max"),
    worst_mode_max=("mode_max", "max"),
    lowest_overlap=("overlap_min", "min"),
    worst_n_negative=("n_negative", "max"),
    worst_negative_ci=("ci_pred_min", "min"),
    worst_n_below_1e4=("n_below_minus_1e4", "max"),
    worst_n_below_1e3=("n_below_minus_1e3", "max"),
    spectral_seeds=("spectral_pass", "sum"),
    modal_seeds=("modal_pass", "sum"),
    positive_seeds=("strict_positivity", "sum"),
    complete_seeds=("complete_pass", "sum"),
).reset_index()

summary["robust_pass"] = summary.complete_seeds == 3

# Paired comparison against C22 (w_neg=1)
metrics = [
    "spectral_mean",
    "spectral_max",
    "mode_mean",
    "n_negative",
    "n_below_minus_1e4",
    "n_below_minus_1e3",
]

base = df[df.w_neg == 1][
    ["w_cr", "seed", "region"] + metrics
]

paired = df[df.w_neg > 1].merge(
    base,
    on=["w_cr", "seed", "region"],
    suffixes=("", "_C22"),
    validate="many_to_one",
)

for m in metrics:
    paired["delta_" + m] = (
        paired[m] - paired[m + "_C22"]
    )

# Save all results
df.to_csv(
    OUT / "C23B_V1_ALL_REGIONS.csv",
    index=False,
)
full.to_csv(
    OUT / "C23B_V1_PER_SEED.csv",
    index=False,
)
summary.to_csv(
    OUT / "C23B_V1_BY_CONFIGURATION.csv",
    index=False,
)
paired.to_csv(
    OUT / "C23B_V1_PAIRED_VS_C22.csv",
    index=False,
)
pd.concat(worst, ignore_index=True).to_csv(
    OUT / "C23B_V1_WORST_SPECTRAL_POINTS.csv",
    index=False,
)

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", None)

def show(name, data, columns):
    print("\n==========", name, "==========")
    print(
        data[columns].to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}",
        )
    )

show(
    "FULL DOMAIN: SPECTRAL + MODAL + POSITIVITY",
    full,
    [
        "w_cr", "w_neg", "seed",
        "spectral_mean", "spectral_max",
        "mode_mean", "mode_max", "overlap_min",
        "n_negative", "ci_pred_min",
        "n_below_minus_1e4", "n_below_minus_1e3",
        "spectral_pass", "modal_pass",
        "strict_positivity", "complete_pass",
    ],
)

show(
    "ROBUST VERDICT BY CONFIGURATION",
    summary,
    [
        "w_cr", "w_neg",
        "worst_spectral_mean", "worst_spectral_max",
        "worst_mode_mean", "lowest_overlap",
        "worst_n_negative", "worst_negative_ci",
        "spectral_seeds", "modal_seeds",
        "positive_seeds", "complete_seeds",
        "robust_pass",
    ],
)

show(
    "TARGET 43 NEVER-SUPERVISED POINTS",
    df[df.region == "target_43"],
    [
        "w_cr", "w_neg", "seed",
        "spectral_mean", "spectral_max",
        "mode_mean", "n_negative",
    ],
)

show(
    "PAIRED CHANGES VS C22 - FULL DOMAIN",
    paired[paired.region == "full"],
    [
        "w_cr", "w_neg", "seed",
        "delta_spectral_mean",
        "delta_spectral_max",
        "delta_mode_mean",
        "delta_n_negative",
        "delta_n_below_minus_1e4",
        "delta_n_below_minus_1e3",
    ],
)

print("\nC23B AGGREGATION: PASS")
