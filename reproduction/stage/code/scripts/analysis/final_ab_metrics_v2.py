#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd()
RES = Path("results/learning/global_pinn")
OUT = RES / "FINAL_AB_20261012_V2"
FIG = OUT / "figures"

FIG.mkdir(parents=True, exist_ok=True)

SEEDS = (12345, 23456, 34567)

A_ROOT = Path(os.environ.get(
    "A_FINAL_AUDIT_ROOT",
    str(RES / "C16_v5_full_domain_results")
))

B_ROOT = RES / "C26_B34_wcr08_v1_audit"

B_ANCHORS = Path(
    "assets/anchors/C26_B34_wcr08_v1/"
    "C12D_ANCHORS_B_N034.csv"
)

A_FREEZE = RES / "C14_FINAL_A_ANCHOR_BUDGET.json"

REQUIRED = [
    "global_index", "Mach", "alpha",
    "cr_ref", "ci_ref",
    "cr_pred", "ci_pred",
    "p_rel_l2", "overlap",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_a_anchors():
    matches = sorted(Path("assets/anchors").rglob(
        "C12D_ANCHORS_A_N030.csv"
    ))

    valid = []

    for path in matches:
        d = pd.read_csv(path)

        if (
            "global_index" in d.columns
            and len(d) == 30
            and d.global_index.is_unique
        ):
            valid.append((
                path,
                set(d.global_index.astype(int))
            ))

    if not valid:
        raise RuntimeError(
            "No valid A_N030 anchor dataset found. "
            "Inspect assets/anchors before proceeding."
        )

    distinct = {
        tuple(sorted(ids))
        for _, ids in valid
    }

    print("========== A ANCHOR DATASETS ==========")

    for path, ids in valid:
        print(path, "n=", len(ids))

    if len(distinct) != 1:
        raise RuntimeError(
            "Multiple different A_N030 anchor sets. "
            "Cannot identify frozen training anchors safely."
        )

    return valid[0][1]


def get_frame(branch, seed):
    budget = 30 if branch == "A" else 34

    run = (
        f"{branch}_N{budget:03d}_"
        f"seed{seed}_steps10000"
    )

    root = A_ROOT if branch == "A" else B_ROOT
    path = root / run / "pointwise.csv"

    if not path.is_file():
        print("\nEXPECTED AUDIT MISSING:", path)
        print("\nAVAILABLE CANDIDATES:")

        for p in sorted(RES.glob(
            f"**/A_N030_seed{seed}_steps10000/pointwise.csv"
        ))[:30]:
            print(p)

        raise FileNotFoundError(path)

    x = pd.read_csv(path)

    missing = set(REQUIRED) - set(x.columns)

    if missing:
        raise RuntimeError(
            f"Missing {sorted(missing)} in {path}"
        )

    expected = 3809 if branch == "A" else 5403

    if len(x) != expected:
        raise RuntimeError(
            f"{path}: expected {expected}, got {len(x)}"
        )

    if not x.global_index.is_unique:
        raise RuntimeError(
            f"Duplicate indices: {path}"
        )

    if not np.isfinite(
        x[REQUIRED[1:]].to_numpy(dtype=float)
    ).all():
        raise RuntimeError(
            f"Nonfinite audit data: {path}"
        )

    x = x.set_index("global_index").sort_index()

    x["ec"] = np.hypot(
        x.cr_pred - x.cr_ref,
        x.ci_pred - x.ci_ref
    ) / np.maximum(
        np.hypot(x.cr_ref, x.ci_ref),
        1e-15
    )

    x["ecr"] = x.cr_pred - x.cr_ref
    x["eci"] = x.ci_pred - x.ci_ref

    x["omega_i_ref"] = x.alpha * x.ci_ref
    x["omega_i_pred"] = x.alpha * x.ci_pred

    print(
        f"{branch} seed={seed} "
        f"n={len(x)} "
        f"source={path}"
    )

    return x, path


def calculate(x, branch, seed, region):
    cr_abs = x.ecr.abs()
    ci_abs = x.eci.abs()
    omega_abs = (
        x.omega_i_pred - x.omega_i_ref
    ).abs()

    negatives = x.ci_pred < 0

    return {
        "branch": branch,
        "seed": seed,
        "region": region,
        "n": len(x),
        "spectral_mean": x.ec.mean(),
        "spectral_median": x.ec.median(),
        "spectral_p95": x.ec.quantile(.95),
        "spectral_p99": x.ec.quantile(.99),
        "spectral_max": x.ec.max(),
        "cr_mae": cr_abs.mean(),
        "cr_rmse": np.sqrt(np.mean(x.ecr**2)),
        "cr_max_abs": cr_abs.max(),
        "cr_bias": x.ecr.mean(),
        "ci_mae": ci_abs.mean(),
        "ci_rmse": np.sqrt(np.mean(x.eci**2)),
        "ci_max_abs": ci_abs.max(),
        "ci_bias": x.eci.mean(),
        "omega_i_mae": omega_abs.mean(),
        "omega_i_max_abs": omega_abs.max(),
        "mode_mean": x.p_rel_l2.mean(),
        "mode_median": x.p_rel_l2.median(),
        "mode_p95": x.p_rel_l2.quantile(.95),
        "mode_p99": x.p_rel_l2.quantile(.99),
        "mode_max": x.p_rel_l2.max(),
        "overlap_mean": x.overlap.mean(),
        "overlap_p05": x.overlap.quantile(.05),
        "overlap_p01": x.overlap.quantile(.01),
        "overlap_min": x.overlap.min(),
        "gauge_l2_mean": (
            x.p_gauge_rel_l2.mean()
            if "p_gauge_rel_l2" in x else np.nan
        ),
        "gauge_l2_max": (
            x.p_gauge_rel_l2.max()
            if "p_gauge_rel_l2" in x else np.nan
        ),
        "gauge_abs_max": (
            x.gauge_abs_error.max()
            if "gauge_abs_error" in x else np.nan
        ),
        "n_negative": int(negatives.sum()),
        "ci_min": x.ci_pred.min(),
        "n_spectral_gt_5pct": int((x.ec > .05).sum()),
        "n_mode_gt_0p1": int(
            (x.p_rel_l2 > .1).sum()
        ),
    }


def save_csv(name, d):
    p = OUT / name
    content = d.to_csv(index=False)

    if p.exists() and p.read_text() != content:
        raise RuntimeError(
            "Refusing to overwrite changed report: " + str(p)
        )

    if not p.exists():
        p.write_text(content)


def plot_mode_map(x, branch, seed):
    fig, ax = plt.subplots(figsize=(8, 5))

    im = ax.scatter(
        x.Mach,
        x.alpha,
        c=x.p_rel_l2,
        s=6,
        rasterized=True,
    )

    ax.set_xlabel("Mach number M")
    ax.set_ylabel("Wavenumber alpha")
    ax.set_title(
        f"Branch {branch} — modal relative L2 "
        f"(seed {seed})"
    )

    fig.colorbar(
        im,
        ax=ax,
        label="Phase-invariant relative L2",
    )

    fig.tight_layout()

    fig.savefig(
        FIG / f"{branch}_seed{seed}_modal_error.png",
        dpi=220,
    )

    plt.close(fig)


print("========== FROZEN CONFIGURATION ==========")

if A_FREEZE.is_file():
    print("A freeze manifest:", A_FREEZE)
    print(A_FREEZE.read_text()[:6000])
else:
    print("WARNING: A freeze manifest missing:", A_FREEZE)

a_ids = get_a_anchors()

if not B_ANCHORS.is_file():
    raise FileNotFoundError(B_ANCHORS)

b_data = pd.read_csv(B_ANCHORS)

assert len(b_data) == 34
assert b_data.global_index.is_unique

b_ids = set(b_data.global_index.astype(int))

print("\n========== FINAL AUDITS ==========")

all_rows = []
worst_rows = []
sources = []
references = {}

for branch, ids in (
    ("A", a_ids),
    ("B", b_ids),
):
    expected_holdout = 3779 if branch == "A" else 5369

    for seed in SEEDS:
        x, source = get_frame(branch, seed)

        if not ids.issubset(set(x.index)):
            raise RuntimeError(
                f"Anchor indices absent: {branch} {seed}"
            )

        ref = x[[
            "Mach", "alpha", "cr_ref", "ci_ref"
        ]].to_numpy()

        if branch in references:
            np.testing.assert_allclose(
                ref,
                references[branch],
                rtol=0,
                atol=1e-12,
            )
        else:
            references[branch] = ref

        full = x
        holdout = x.loc[~x.index.isin(ids)]

        if len(holdout) != expected_holdout:
            raise RuntimeError(
                f"Holdout cardinality wrong: {branch}"
            )

        regions = {
            "full": full,
            "holdout": holdout,
            "anchors": x.loc[x.index.isin(ids)],
            "near_neutral_ci_ref_le_1e-3":
                holdout.loc[holdout.ci_ref <= 1e-3],
        }

        for flag in (
            "low_alpha",
            "near_sonic",
            "supersonic",
            "support_boundary",
            "top5_complexity",
        ):
            if flag in holdout.columns:
                mask = (
                    holdout[flag]
                    .astype(str)
                    .str.lower()
                    .isin(("true", "1"))
                )

                regions[flag] = holdout.loc[mask]

        for region, z in regions.items():
            if len(z):
                all_rows.append(
                    calculate(z, branch, seed, region)
                )

        top = holdout.nlargest(
            10, "p_rel_l2"
        ).reset_index().copy()

        if "branch" in top.columns:
            if not top["branch"].astype(str).str.upper().eq(branch).all():
                raise RuntimeError(
                    f"Incorrect branch labels: {branch} seed={seed}"
                )
        else:
            top.insert(0, "branch", branch)

        if "seed" in top.columns:
            if not pd.to_numeric(top["seed"]).eq(seed).all():
                raise RuntimeError(
                    f"Incorrect seed labels: {branch} seed={seed}"
                )
        else:
            top.insert(1, "seed", seed)

        worst_rows.append(top)

        sources.append({
            "branch": branch,
            "seed": seed,
            "audit_path": str(source),
            "audit_sha256": sha(source),
        })

        plot_mode_map(holdout, branch, seed)


metrics = pd.DataFrame(all_rows)
worst = pd.concat(worst_rows, ignore_index=True)
source_df = pd.DataFrame(sources)

# One row per branch/seed on the unsupervised holdout.
main = metrics.loc[
    metrics.region == "holdout"
].copy()

main["spectral_pass"] = (
    (main.spectral_mean < .02)
    & (main.spectral_max < .05)
)

main["modal_pass"] = (
    (main.mode_mean <= .114500)
    & (main.mode_p95 <= .198526)
    & (main.mode_max <= .283094)
    & (main.overlap_min >= .979908)
)

full_ci = metrics.loc[
    metrics.region == "full",
    ["branch", "seed", "n_negative", "ci_min"]
].rename(columns={
    "n_negative": "n_negative_full",
    "ci_min": "ci_min_full",
})

main = main.merge(
    full_ci,
    on=["branch", "seed"],
    validate="one_to_one",
)

main["positivity_pass"] = main.ci_min_full > 0

main["selected_model"] = (
    (main.branch == "B")
    & (main.seed == 34567)
)

numeric = main.select_dtypes(
    include=[np.number]
).columns.tolist()

summary = main.groupby("branch")[numeric].agg(
    ["mean", "std", "min", "max"]
)

summary.columns = [
    f"{a}_{b}" for a, b in summary.columns
]

summary = summary.reset_index()

save_csv("FINAL_AB_PER_SEED.csv", main)
save_csv("FINAL_AB_ALL_REGIONS.csv", metrics)
save_csv("FINAL_AB_THREE_SEED_SUMMARY.csv", summary)
save_csv("FINAL_AB_WORST_MODES.csv", worst)
save_csv("FINAL_AB_INPUT_SOURCES.csv", source_df)

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", None)


def show(title, frame, cols):
    print("\n==========", title, "==========")
    print(frame[cols].to_string(
        index=False,
        float_format=lambda v: f"{v:.8f}"
    ))


show(
    "FINAL SPECTRAL TABLE — HOLDOUT",
    main,
    [
        "branch", "seed", "n",
        "spectral_mean", "spectral_p95",
        "spectral_p99", "spectral_max",
        "cr_mae", "cr_max_abs",
        "ci_mae", "ci_max_abs",
        "omega_i_mae", "omega_i_max_abs",
        "n_negative_full", "ci_min_full",
        "spectral_pass",
    ]
)

show(
    "FINAL MODAL TABLE — HOLDOUT",
    main,
    [
        "branch", "seed", "n",
        "mode_mean", "mode_median",
        "mode_p95", "mode_p99",
        "mode_max", "overlap_mean",
        "overlap_p05", "overlap_p01",
        "overlap_min",
        "gauge_l2_mean", "gauge_l2_max",
        "gauge_abs_max",
        "modal_pass",
    ]
)

show(
    "WORST MODAL POINTS",
    worst,
    [
        "branch", "seed",
        "global_index", "Mach", "alpha",
        "p_rel_l2", "overlap",
        "ec", "cr_ref", "cr_pred",
        "ci_ref", "ci_pred",
    ]
)

show(
    "REGIONAL MODAL METRICS",
    metrics.loc[
        ~metrics.region.isin(("full", "anchors", "holdout"))
    ],
    [
        "branch", "seed", "region", "n",
        "spectral_mean", "spectral_max",
        "mode_mean", "mode_p95",
        "mode_max", "overlap_min",
        "n_negative",
    ]
)

print("\n========== SOURCE AUDITS ==========")
print(source_df.to_string(index=False))

print("\nFINAL AB METRICS: PASS")
print("OUTPUT:", OUT)
