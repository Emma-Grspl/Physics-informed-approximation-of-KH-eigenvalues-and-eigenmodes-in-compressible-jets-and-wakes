#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("results/learning/global_pinn")
OUT = ROOT / "C24B_B34_targeted_v1_sweep"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (12345, 23456, 34567)
NEW_IDS = {9124, 9157, 4530, 4537, 8716, 8747}

a28 = pd.read_csv(
    "assets/anchors/C20B_targeted_v2/"
    "C12D_ANCHORS_B_N028.csv"
)

a32 = pd.read_csv(
    "assets/anchors/C20B_targeted_v2/"
    "C12D_ANCHORS_B_N032.csv"
)

a34 = pd.read_csv(
    "assets/anchors/C24B_B34_targeted_v1/"
    "C12D_ANCHORS_B_N034.csv"
)

e34 = pd.read_csv(
    "assets/anchors/C24B_B34_targeted_v1/"
    "C12D_EVAL_B_N034.csv"
)

ids28 = set(a28.global_index.astype(int))
ids32 = set(a32.global_index.astype(int))
ids34 = set(a34.global_index.astype(int))

assert len(ids28) == 28
assert len(ids34) == 34
assert ids34 - ids28 == NEW_IDS
assert len(e34) == 5369
assert not ids34.intersection(
    set(e34.global_index.astype(int))
)

print("B34 DATASET VALIDATION: PASS")


def load(model, seed):

    run = (
        f"B_N028_seed{seed}_steps10000"
        if model == "C23_B28"
        else f"B_N034_seed{seed}_steps10000"
    )

    folder = (
        "C23B_wcr06_wneg0100_v1_audit"
        if model == "C23_B28"
        else "C24B_B34_targeted_v1_audit"
    )

    path = ROOT / folder / run / "pointwise.csv"

    if not path.is_file():
        raise FileNotFoundError(path)

    x = pd.read_csv(
        path,
        low_memory=False
    )

    columns = [
        "global_index", "Mach", "alpha",
        "cr_ref", "ci_ref",
        "cr_pred", "ci_pred",
        "p_rel_l2", "overlap"
    ]

    missing = set(columns) - set(x.columns)

    if missing:
        raise RuntimeError(
            f"Missing columns in {path}: {missing}"
        )

    if len(x) != 5403:
        raise RuntimeError(
            f"Wrong audit size: {path}"
        )

    if not x.global_index.is_unique:
        raise RuntimeError(
            f"Duplicate global indices: {path}"
        )

    x = x.set_index(
        "global_index"
    ).sort_index()

    if not np.isfinite(
        x[columns[1:]].to_numpy(dtype=float)
    ).all():
        raise RuntimeError(
            f"Nonfinite values in {path}"
        )

    x["ec"] = np.hypot(
        x.cr_pred - x.cr_ref,
        x.ci_pred - x.ci_ref
    ) / np.maximum(
        np.hypot(x.cr_ref, x.ci_ref),
        1e-15
    )

    x["ecr"] = abs(
        x.cr_pred - x.cr_ref
    )

    x["eci"] = abs(
        x.ci_pred - x.ci_ref
    )

    return x


def metrics(x, model, seed, region):

    return {
        "model": model,
        "seed": seed,
        "region": region,
        "n": len(x),

        "ec_mean": x.ec.mean(),
        "ec_p95": x.ec.quantile(.95),
        "ec_max": x.ec.max(),

        "cr_mae": x.ecr.mean(),
        "ci_mae": x.eci.mean(),

        "ci_bias": (
            x.ci_pred - x.ci_ref
        ).mean(),

        "mode_mean": x.p_rel_l2.mean(),
        "mode_p95": x.p_rel_l2.quantile(.95),
        "mode_max": x.p_rel_l2.max(),

        "overlap_min": x.overlap.min(),

        "n_mode_gt_0p2": int(
            (x.p_rel_l2 > .2).sum()
        ),

        "n_negative": int(
            (x.ci_pred < 0).sum()
        ),

        "n_below_minus_1e4": int(
            (x.ci_pred < -1e-4).sum()
        ),

        "n_below_minus_1e3": int(
            (x.ci_pred < -1e-3).sum()
        ),

        "ci_pred_min": x.ci_pred.min(),
    }


rows = []
worst = []
added_anchor_rows = []

for seed in SEEDS:

    c23 = load("C23_B28", seed)
    c24 = load("C24B_B34", seed)

    if not c23.index.equals(c24.index):
        raise RuntimeError(
            f"Different indices, seed={seed}"
        )

    refcols = [
        "Mach", "alpha", "cr_ref", "ci_ref"
    ]

    if not np.allclose(
        c23[refcols].to_numpy(),
        c24[refcols].to_numpy(),
        rtol=0,
        atol=1e-12
    ):
        raise RuntimeError(
            f"Reference mismatch, seed={seed}"
        )

    for model, x in [
        ("C23_B28", c23),
        ("C24B_B34", c24),
    ]:

        common = ~x.index.isin(ids34)

        target = (
            x.Mach.between(.25, .55)
            & (x.alpha >= .90)
            & ~x.index.isin(ids32)
            & common
        )

        regions = {
            "full_5403":
                np.ones(len(x), dtype=bool),

            "common_holdout_5369":
                common,

            "target_43":
                target,

            "low_alpha_mid_M":
                common
                & x.Mach.between(.45, .95)
                & x.alpha.between(.05, .15),

            "supersonic_cr":
                common
                & x.Mach.between(1.20, 1.40)
                & x.alpha.between(.10, .20),

            "near_neutral":
                common
                & x.Mach.between(1.48, 1.495)
                & x.alpha.between(.03, .05),

            "ci_ref_le_1e3":
                common
                & (x.ci_ref <= 1e-3),

            "six_added_anchors":
                x.index.isin(NEW_IDS),
        }

        assert int(common.sum()) == 5369
        assert int(target.sum()) == 43
        assert int(
            regions["six_added_anchors"].sum()
        ) == 6

        for region, mask in regions.items():

            z = x.loc[mask]

            if z.empty:
                raise RuntimeError(
                    f"Empty region: {region}"
                )

            rows.append(
                metrics(
                    z, model, seed, region
                )
            )

        # Worst remaining errors excluding all B34 anchors.
        top = (
            x.loc[common]
            .nlargest(15, "ec")
            .copy()
        )

        top["model"] = model
        top["seed"] = seed

        worst.append(
            top.reset_index()
        )

        # Added anchors are diagnostic only;
        # they must not determine generalization.
        z = x.loc[sorted(NEW_IDS)].copy()

        z["model"] = model
        z["seed"] = seed

        added_anchor_rows.append(
            z.reset_index()
        )


df = pd.DataFrame(rows)

full = df[
    df.region == "full_5403"
].copy()

holdout = df[
    df.region == "common_holdout_5369"
].copy()

holdout["spectral_pass"] = (
    (holdout.ec_mean < .02)
    & (holdout.ec_max < .05)
)

holdout["modal_pass"] = (
    (holdout.mode_mean <= .114500)
    & (holdout.mode_p95 <= .198526)
    & (holdout.mode_max <= .283094)
    & (holdout.overlap_min >= .979908)
)

full_negative = full[
    ["model", "seed", "n_negative"]
].rename(
    columns={
        "n_negative": "n_negative_full"
    }
)

holdout = holdout.merge(
    full_negative,
    on=["model", "seed"],
    validate="one_to_one"
)

holdout["positive_full"] = (
    holdout.n_negative_full == 0
)

holdout["complete_pass"] = (
    holdout.spectral_pass
    & holdout.modal_pass
    & holdout.positive_full
)

# Paired comparison, on identical points per region.
a = df[
    df.model == "C23_B28"
].drop(columns="model")

b = df[
    df.model == "C24B_B34"
].drop(columns="model")

paired = b.merge(
    a,
    on=["seed", "region", "n"],
    suffixes=("_B34", "_B28"),
    validate="one_to_one"
)

for m in (
    "ec_mean",
    "ec_max",
    "cr_mae",
    "ci_mae",
    "mode_mean",
    "mode_max",
    "n_negative",
    "n_below_minus_1e4",
    "n_below_minus_1e3",
):
    paired["delta_" + m] = (
        paired[m + "_B34"]
        - paired[m + "_B28"]
    )

worst = pd.concat(
    worst,
    ignore_index=True
)

added = pd.concat(
    added_anchor_rows,
    ignore_index=True
)


def save_csv(filename, frame):
    path = OUT / filename
    content = frame.to_csv(index=False)

    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(
                f"Existing different output: {path}"
            )
    else:
        path.write_text(content)


save_csv(
    "C24B_V1_ALL_REGIONS.csv", df
)

save_csv(
    "C24B_V1_COMMON_HOLDOUT.csv", holdout
)

save_csv(
    "C24B_V1_PAIRED_CHANGES.csv", paired
)

save_csv(
    "C24B_V1_WORST_POINTS.csv", worst
)

save_csv(
    "C24B_V1_SIX_ADDED_ANCHORS.csv", added
)


pd.set_option("display.width", 240)
pd.set_option("display.max_columns", None)


def show(title, frame, columns):

    print(
        "\n========== "
        + title
        + " =========="
    )

    print(
        frame[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )


show(
    "MAIN VERDICT — COMMON HOLDOUT",
    holdout,
    [
        "model", "seed",
        "ec_mean", "ec_max",
        "cr_mae", "ci_mae",
        "mode_mean", "mode_p95",
        "mode_max", "overlap_min",
        "n_negative_full",
        "spectral_pass",
        "modal_pass",
        "positive_full",
        "complete_pass",
    ]
)

show(
    "FULL DOMAIN — DESCRIPTIVE",
    full,
    [
        "model", "seed",
        "ec_mean", "ec_max",
        "mode_mean", "mode_max",
        "overlap_min",
        "n_negative",
        "n_below_minus_1e4",
        "n_below_minus_1e3",
        "ci_pred_min",
    ]
)

for region in (
    "target_43",
    "low_alpha_mid_M",
    "supersonic_cr",
    "near_neutral",
    "ci_ref_le_1e3",
):
    show(
        region,
        df[df.region == region],
        [
            "model", "seed", "n",
            "ec_mean", "ec_max",
            "cr_mae", "ci_mae",
            "ci_bias",
            "mode_mean",
            "n_negative",
            "ci_pred_min",
        ]
    )

show(
    "PAIRED DIFFERENCES B34 MINUS B28",
    paired[
        paired.region == "common_holdout_5369"
    ],
    [
        "seed",
        "delta_ec_mean",
        "delta_ec_max",
        "delta_cr_mae",
        "delta_ci_mae",
        "delta_mode_mean",
        "delta_mode_max",
        "delta_n_negative",
    ]
)

show(
    "15 WORST UNSUPERVISED POINTS — B34",
    worst[
        worst.model == "C24B_B34"
    ],
    [
        "seed", "global_index",
        "Mach", "alpha",
        "ec", "ecr", "eci",
        "cr_ref", "cr_pred",
        "ci_ref", "ci_pred",
        "p_rel_l2", "overlap",
    ]
)

show(
    "SIX NEW ANCHORS — DIAGNOSTIC ONLY",
    added,
    [
        "model", "seed",
        "global_index",
        "Mach", "alpha",
        "ec",
        "cr_ref", "cr_pred",
        "ci_ref", "ci_pred",
        "p_rel_l2",
    ]
)

print("\nC24B AGGREGATION: PASS")
