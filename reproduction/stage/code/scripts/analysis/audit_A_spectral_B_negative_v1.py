#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

R = Path("results/learning/global_pinn")
OUT = R / "FINAL_AB_DIAGNOSTICS_V1"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (12345, 23456, 34567)

A_ROOT = R / "C16_v5_full_domain_results"
B_ROOT = R / "C26_B34_wcr08_v1_audit"

A_ANCHORS = Path(
    "assets/anchors/C12d/C12D_ANCHORS_A_N030.csv"
)
B_ANCHORS = Path(
    "assets/anchors/C26_B34_wcr08_v1/"
    "C12D_ANCHORS_B_N034.csv"
)


def save(name, frame):
    path = OUT / name
    content = frame.to_csv(index=False)

    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(
                "Refusing overwrite: " + str(path)
            )
    else:
        path.write_text(content)

    return path


def load(branch, seed):
    budget = 30 if branch == "A" else 34
    root = A_ROOT if branch == "A" else B_ROOT
    run = f"{branch}_N{budget:03d}_seed{seed}_steps10000"
    path = root / run / "pointwise.csv"

    x = pd.read_csv(path).set_index("global_index")

    expected = 3809 if branch == "A" else 5403

    assert len(x) == expected
    assert x.index.is_unique

    cols = [
        "Mach", "alpha",
        "cr_ref", "ci_ref",
        "cr_pred", "ci_pred",
    ]

    assert np.isfinite(x[cols].to_numpy()).all()

    return x, path


def error(x, ci_column="ci_pred"):
    return np.hypot(
        x.cr_pred - x.cr_ref,
        x[ci_column] - x.ci_ref
    ) / np.maximum(
        np.hypot(x.cr_ref, x.ci_ref),
        1e-15
    )


a_ids = set(
    pd.read_csv(A_ANCHORS).global_index.astype(int)
)
b_ids = set(
    pd.read_csv(B_ANCHORS).global_index.astype(int)
)

assert len(a_ids) == 30
assert len(b_ids) == 34

a_rows = []
a_worst = []

b_rows = []
b_negative = []
b_regions = []

sources = []

print("========== A: SPECTRAL DIAGNOSTIC ==========")

for seed in SEEDS:
    x, path = load("A", seed)

    sources.append({
        "branch": "A",
        "seed": seed,
        "audit": str(path),
        "sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    })

    x = x.loc[~x.index.isin(a_ids)].copy()
    assert len(x) == 3779

    x["ec"] = error(x)
    x["cr_error"] = x.cr_pred - x.cr_ref
    x["ci_error"] = x.ci_pred - x.ci_ref
    x["abs_c_ref"] = np.hypot(x.cr_ref, x.ci_ref)
    x["abs_delta_c"] = np.hypot(
        x.cr_error, x.ci_error
    )

    x["ci_fraction_of_squared_error"] = (
        x.ci_error**2
        / np.maximum(x.abs_delta_c**2, 1e-30)
    )

    x["alpha_band"] = pd.cut(
        x.alpha,
        bins=[
            -0.001, 0.005, 0.02, 0.05,
            0.1, 0.2, 0.5, 1.0, 2.0, 4.0
        ],
    )

    x["ref_norm_band"] = pd.cut(
        x.abs_c_ref,
        bins=[
            -0.001, 0.03, 0.05, 0.08,
            0.15, 0.3, 0.6, 1.0, 2.0
        ],
    )

    for grouping in ("alpha_band", "ref_norm_band"):
        for band, z in x.groupby(
            grouping, observed=True
        ):
            a_rows.append({
                "seed": seed,
                "grouping": grouping,
                "band": str(band),
                "n": len(z),
                "ec_mean": z.ec.mean(),
                "ec_p95": z.ec.quantile(.95),
                "ec_max": z.ec.max(),
                "n_ec_gt_5pct": int((z.ec > .05).sum()),
                "n_ec_gt_20pct": int((z.ec > .2).sum()),
                "cr_mae": z.cr_error.abs().mean(),
                "ci_mae": z.ci_error.abs().mean(),
                "ci_bias": z.ci_error.mean(),
                "ci_squared_error_fraction_mean":
                    z.ci_fraction_of_squared_error.mean(),
            })

    top = x.nlargest(30, "ec").reset_index()
    top.insert(0, "seed", seed)
    a_worst.append(top)

    print(
        f"A seed={seed} | "
        f"mean={x.ec.mean():.6%} "
        f"p95={x.ec.quantile(.95):.6%} "
        f"max={x.ec.max():.6%} "
        f"n>5%={(x.ec > .05).sum()} "
        f"n>20%={(x.ec > .2).sum()}"
    )


save(
    "A_SPECTRAL_BINS.csv",
    pd.DataFrame(a_rows)
)

a_worst = pd.concat(a_worst, ignore_index=True)

save("A_TOP_30_SPECTRAL_ERRORS.csv", a_worst)


print("\n========== B: NEGATIVE CI AND PROJECTION ==========")

for seed in SEEDS:
    x, path = load("B", seed)

    sources.append({
        "branch": "B",
        "seed": seed,
        "audit": str(path),
        "sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    })

    raw = x.copy()

    x["ci_pred_raw"] = x.ci_pred.copy()

    # This is the requested final-output projection.
    x["ci_pred"] = np.maximum(
        x.ci_pred_raw.to_numpy(), 0.0
    )

    x["ci_was_clipped"] = x.ci_pred_raw < 0

    x["ec_raw"] = error(raw)
    x["ec_projected"] = error(x)

    # For nonnegative reference growth rates, projection
    # must never increase the complex relative error.
    positive_ref = x.ci_ref >= 0

    if (
        x.loc[positive_ref, "ec_projected"].to_numpy()
        > x.loc[positive_ref, "ec_raw"].to_numpy()
        + 1e-12
    ).any():
        raise RuntimeError(
            "Nonnegative projection error monotonicity failed"
        )

    bad = x.loc[x.ci_was_clipped].copy()
    bad["negative_magnitude"] = -bad.ci_pred_raw
    bad["ci_raw_error"] = bad.ci_pred_raw - bad.ci_ref
    bad["ci_projected_error"] = -bad.ci_ref

    bad["seed"] = seed
    b_negative.append(bad.reset_index())

    holdout = x.loc[~x.index.isin(b_ids)]
    assert len(holdout) == 5369

    magnitudes = bad.negative_magnitude.to_numpy()

    b_rows.append({
        "seed": seed,
        "n_full": len(x),
        "n_holdout": len(holdout),
        "n_negative_full": len(bad),
        "n_negative_holdout": int(
            holdout.ci_was_clipped.sum()
        ),
        "fraction_negative_full": len(bad) / len(x),
        "negative_abs_mean":
            magnitudes.mean() if len(bad) else 0.0,
        "negative_abs_median":
            np.median(magnitudes) if len(bad) else 0.0,
        "negative_abs_p95":
            np.quantile(magnitudes, .95)
            if len(bad) else 0.0,
        "negative_abs_max":
            magnitudes.max() if len(bad) else 0.0,
        "negative_ref_ci_min":
            bad.ci_ref.min() if len(bad) else np.nan,
        "negative_ref_ci_max":
            bad.ci_ref.max() if len(bad) else np.nan,
        "n_negative_with_positive_reference":
            int((bad.ci_ref > 0).sum()),
        "n_negative_with_nonpositive_reference":
            int((bad.ci_ref <= 0).sum()),
        "raw_ec_mean": holdout.ec_raw.mean(),
        "projected_ec_mean": holdout.ec_projected.mean(),
        "raw_ec_max": holdout.ec_raw.max(),
        "projected_ec_max": holdout.ec_projected.max(),
        "projected_ci_min": x.ci_pred.min(),
        "projected_n_negative": int((x.ci_pred < 0).sum()),
        "projected_n_zero": int((x.ci_pred == 0).sum()),
    })

    if len(bad):
        bad["Mach_band"] = pd.cut(
            bad.Mach,
            bins=[
                -0.001, .25, .5, .75, 1.0,
                1.25, 1.4, 1.51
            ],
        )

        bad["alpha_band"] = pd.cut(
            bad.alpha,
            bins=[
                -0.001, .005, .02, .05,
                .1, .2, .5, 1.01
            ],
        )

        for grouping in ("Mach_band", "alpha_band"):
            for band, z in bad.groupby(
                grouping, observed=True
            ):
                b_regions.append({
                    "seed": seed,
                    "grouping": grouping,
                    "band": str(band),
                    "n_negative": len(z),
                    "negative_abs_max":
                        z.negative_magnitude.max(),
                    "ci_ref_min": z.ci_ref.min(),
                    "ci_ref_max": z.ci_ref.max(),
                })

    # Raw values retained alongside the corrected output.
    output = x.reset_index()

    save(
        f"B_SEED{seed}_PROJECTED_POINTWISE.csv",
        output
    )

    print(
        f"B seed={seed} | "
        f"n_negative={len(bad)} "
        f"min_raw_ci={raw.ci_pred.min():.9e} "
        f"raw_mean={holdout.ec_raw.mean():.7f} "
        f"projected_mean={holdout.ec_projected.mean():.7f} "
        f"raw_max={holdout.ec_raw.max():.7f} "
        f"projected_max={holdout.ec_projected.max():.7f}"
    )


b_summary = pd.DataFrame(b_rows)
b_negative = pd.concat(
    b_negative, ignore_index=True
)
b_regions = pd.DataFrame(b_regions)

save("B_NEGATIVE_CI_SUMMARY.csv", b_summary)
save("B_NEGATIVE_CI_POINTWISE.csv", b_negative)
save("B_NEGATIVE_CI_REGIONS.csv", b_regions)

save("SOURCE_MANIFEST.csv", pd.DataFrame(sources))

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", None)


print("\n========== B NEGATIVE SUMMARY ==========")

print(b_summary.to_string(
    index=False,
    float_format=lambda v: f"{v:.9e}"
))


print("\n========== B SEED 34567 — ALL NEGATIVE POINTS ==========")

z = (
    b_negative.loc[b_negative.seed == 34567]
    .sort_values("ci_pred_raw")
)

print(z[[
    "global_index", "Mach", "alpha",
    "cr_ref", "ci_ref",
    "ci_pred_raw", "ci_pred",
    "negative_magnitude",
    "ci_raw_error", "ci_projected_error",
    "ec_raw", "ec_projected",
]].to_string(
    index=False,
    float_format=lambda v: f"{v:.9e}"
))


print("\n========== A — WORST SPECTRAL POINTS ==========")

print(a_worst.groupby("seed").head(10)[[
    "seed", "global_index",
    "Mach", "alpha",
    "cr_ref", "ci_ref",
    "cr_pred", "ci_pred",
    "cr_error", "ci_error",
    "abs_c_ref", "abs_delta_c",
    "ec",
    "ci_fraction_of_squared_error",
]].to_string(
    index=False,
    float_format=lambda v: f"{v:.7f}"
))


print("\n========== A — ERROR BY ALPHA ==========")

a_bins = pd.DataFrame(a_rows)

print(
    a_bins.loc[
        a_bins.grouping == "alpha_band",
        [
            "seed", "band", "n",
            "ec_mean", "ec_max",
            "n_ec_gt_5pct",
            "cr_mae", "ci_mae", "ci_bias",
        ],
    ].to_string(
        index=False,
        float_format=lambda v: f"{v:.7f}"
    )
)

print("\nFINAL A/B TARGETED DIAGNOSTIC: PASS")
print("OUTPUT:", OUT)
