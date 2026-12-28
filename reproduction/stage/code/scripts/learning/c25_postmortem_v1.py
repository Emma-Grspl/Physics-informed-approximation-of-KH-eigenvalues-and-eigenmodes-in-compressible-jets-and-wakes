#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

R = Path("results/learning/global_pinn")
OUT = R / "C25_loss_diagnostic_v1"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "C24B": "C24B_B34_targeted_v1",
    "C25A": "C25A_B34_ciweight025_v1",
    "C25B": "C25B_B34_ciweight100_v1",
}

SEEDS = (12345, 23456, 34567)

anchors = pd.read_csv(
    "assets/anchors/C24B_B34_targeted_v1/"
    "C12D_ANCHORS_B_N034.csv"
)

ids34 = set(anchors.global_index.astype(int))

rows = []
worst = []
neutral = []
frames = {}

for model, tag in MODELS.items():
    for seed in SEEDS:

        p = (
            R / f"{tag}_audit"
            / f"B_N034_seed{seed}_steps10000"
            / "pointwise.csv"
        )

        x = pd.read_csv(p)

        assert len(x) == 5403
        assert x.global_index.is_unique

        x = x.set_index("global_index").sort_index()

        cols = [
            "Mach", "alpha",
            "cr_ref", "ci_ref",
            "cr_pred", "ci_pred",
            "p_rel_l2", "overlap"
        ]

        assert np.isfinite(
            x[cols].to_numpy()
        ).all()

        x["ec"] = np.hypot(
            x.cr_pred - x.cr_ref,
            x.ci_pred - x.ci_ref
        ) / np.maximum(
            np.hypot(x.cr_ref, x.ci_ref),
            1e-15
        )

        x["ecr"] = x.cr_pred - x.cr_ref
        x["eci"] = x.ci_pred - x.ci_ref

        frames[(model, seed)] = x

        holdout = x.loc[
            ~x.index.isin(ids34)
        ]

        assert len(holdout) == 5369

        rows.append({
            "model": model,
            "seed": seed,
            "ec_mean": holdout.ec.mean(),
            "ec_p50": holdout.ec.median(),
            "ec_p95": holdout.ec.quantile(.95),
            "ec_p99": holdout.ec.quantile(.99),
            "ec_max": holdout.ec.max(),
            "cr_pred_min": x.cr_pred.min(),
            "cr_pred_max": x.cr_pred.max(),
            "ci_pred_min": x.ci_pred.min(),
            "ci_pred_max": x.ci_pred.max(),
            "n_negative_full": int(
                (x.ci_pred < 0).sum()
            ),
            "n_ec_gt_0p05": int(
                (holdout.ec > .05).sum()
            ),
            "n_ec_gt_0p20": int(
                (holdout.ec > .20).sum()
            ),
            "mode_p99": holdout.p_rel_l2.quantile(.99),
            "mode_max": holdout.p_rel_l2.max(),
            "overlap_min": holdout.overlap.min(),
        })

        w = holdout.nlargest(12, "ec").copy()
        w["model"] = model
        w["seed"] = seed
        worst.append(w.reset_index())

        near = x.loc[
            x.index.isin(ids34)
            & (x.ci_ref < 1e-3)
        ].copy()

        near["model"] = model
        near["seed"] = seed
        neutral.append(near.reset_index())


summary = pd.DataFrame(rows)
worst = pd.concat(worst, ignore_index=True)
neutral = pd.concat(neutral, ignore_index=True)

# Verify identical reference data.
reference = frames[("C24B", 12345)]

for key, x in frames.items():
    assert x.index.equals(reference.index)

    np.testing.assert_allclose(
        x[[
            "Mach", "alpha", "cr_ref", "ci_ref"
        ]].to_numpy(),
        reference[[
            "Mach", "alpha", "cr_ref", "ci_ref"
        ]].to_numpy(),
        rtol=0,
        atol=1e-12
    )


def save(name, df):
    p = OUT / name
    content = df.to_csv(index=False)

    if p.exists():
        if p.read_text() != content:
            raise RuntimeError(
                f"Refusing overwrite: {p}"
            )
    else:
        p.write_text(content)


save("C25_V2_FAILURE_SUMMARY.csv", summary)
save("C25_V2_WORST_POINTS.csv", worst)
save("C25_V2_NEUTRAL_ANCHORS.csv", neutral)

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", None)

def show(title, z, cols):
    print("\n==========", title, "==========")
    print(z[cols].to_string(
        index=False,
        float_format=lambda v: f"{v:.7f}"
    ))


show(
    "DISTRIBUTION OF SPECTRAL ERRORS",
    summary,
    [
        "model", "seed",
        "ec_mean", "ec_p50", "ec_p95",
        "ec_p99", "ec_max",
        "n_ec_gt_0p05", "n_ec_gt_0p20",
        "n_negative_full",
        "cr_pred_min", "cr_pred_max",
        "ci_pred_min", "ci_pred_max",
        "mode_max", "overlap_min"
    ]
)


x = frames[("C25B", 23456)].copy()

x["Mach_band"] = pd.cut(
    x.Mach,
    bins=[-.001, .25, .5, .75, 1., 1.25, 1.4, 1.51],
)

x["alpha_band"] = pd.cut(
    x.alpha,
    bins=[-.001, .005, .02, .05, .1, .2, .5, 1.01],
)

for grouping in ("Mach_band", "alpha_band"):
    z = (
        x.groupby(grouping, observed=True)
        .agg(
            n=("ec", "size"),
            ec_mean=("ec", "mean"),
            ec_max=("ec", "max"),
            ci_min=("ci_pred", "min"),
            mode_max=("p_rel_l2", "max"),
        )
    )

    negatives = (
        x.assign(negative=x.ci_pred < 0)
        .groupby(grouping, observed=True)
        ["negative"].agg(["sum", "mean"])
    )

    z["n_negative"] = negatives["sum"]
    z["negative_fraction"] = negatives["mean"]

    print(f"\n========== C25B 23456 BY {grouping} ==========")
    print(z.to_string(
        float_format=lambda v: f"{v:.6f}"
    ))


show(
    "WORST C25B SEED 23456",
    worst[
        (worst.model == "C25B")
        & (worst.seed == 23456)
    ],
    [
        "global_index", "Mach", "alpha",
        "ec", "ecr", "eci",
        "cr_ref", "cr_pred",
        "ci_ref", "ci_pred",
        "p_rel_l2", "overlap"
    ]
)


show(
    "NEAR-NEUTRAL ANCHORS, ALL MODELS",
    neutral,
    [
        "model", "seed",
        "global_index", "Mach", "alpha",
        "ci_ref", "ci_pred",
        "eci", "ec",
        "p_rel_l2"
    ]
)

print("\nC25 POSTMORTEM: PASS")
