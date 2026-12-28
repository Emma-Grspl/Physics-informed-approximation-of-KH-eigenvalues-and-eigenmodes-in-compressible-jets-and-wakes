from pathlib import Path
import numpy as np
import pandas as pd

R = Path("results/learning/global_pinn")
OUT = R / "C22B_weight_v1_sweep"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (12345, 23456, 34567)
BUDGETS = (20, 28)
WEIGHTS = (1, 3, 6)

a20 = pd.read_csv(
    "assets/anchors/C18_strict/C12D_ANCHORS_B_N020.csv"
)

a28 = pd.read_csv(
    "assets/anchors/C20B_targeted_v2/C12D_ANCHORS_B_N028.csv"
)

a32 = pd.read_csv(
    "assets/anchors/C20B_targeted_v2/C12D_ANCHORS_B_N032.csv"
)

ids20 = set(a20.global_index.astype(int))
ids28 = set(a28.global_index.astype(int))
ids32 = set(a32.global_index.astype(int))

assert ids20.issubset(ids28)
assert ids28.issubset(ids32)

rows = []
reference = None

def load(budget, weight, seed):

    if weight == 1:
        folder = (
            "C18_strict_audit_v3"
            if budget == 20
            else "C20B_targeted_v2_audit"
        )
    else:
        folder = f"C22B_wcr{weight:02d}_v1_audit"

    run = f"B_N{budget:03d}_seed{seed}_steps10000"
    path = R / folder / run / "pointwise.csv"

    if not path.is_file():
        raise FileNotFoundError(path)

    x = pd.read_csv(path, low_memory=False)

    if len(x) != 5403:
        raise RuntimeError(
            f"{path}: expected 5403 points, got {len(x)}"
        )

    x = x.set_index("global_index").sort_index()

    if not x.index.is_unique:
        raise RuntimeError(f"Duplicate global_index: {path}")

    return x

for budget in BUDGETS:
    for weight in WEIGHTS:
        for seed in SEEDS:

            x = load(budget, weight, seed)

            ref = x[["cr_ref", "ci_ref"]]

            if reference is None:
                reference = ref.copy()
            else:
                assert x.index.equals(reference.index)
                assert np.allclose(ref, reference)

            cr_abs = abs(x.cr_pred - x.cr_ref)
            ci_abs = abs(x.ci_pred - x.ci_ref)

            ec = np.hypot(
                x.cr_pred - x.cr_ref,
                x.ci_pred - x.ci_ref
            ) / np.maximum(
                np.hypot(x.cr_ref, x.ci_ref),
                1e-15
            )

            target = (
                x.Mach.between(.25, .55)
                & (x.alpha >= .90)
            )

            regions = {
                "full": np.ones(len(x), dtype=bool),
                "target_43_unseen":
                    target & ~x.index.isin(ids32),
                "outside_target": ~target,
                "original_20_anchors": x.index.isin(ids20),
                "target_8_added": x.index.isin(ids28 - ids20),
            }

            for name, mask in regions.items():

                if not np.any(mask):
                    continue

                z = x.loc[mask]

                rows.append({
                    "budget": budget,
                    "w_cr": weight,
                    "seed": seed,
                    "region": name,
                    "n": len(z),
                    "ec_mean": float(ec[mask].mean()),
                    "ec_max": float(ec[mask].max()),
                    "cr_mae": float(cr_abs[mask].mean()),
                    "cr_max": float(cr_abs[mask].max()),
                    "ci_mae": float(ci_abs[mask].mean()),
                    "ci_max": float(ci_abs[mask].max()),
                    "mode_l2_mean": float(z.p_rel_l2.mean()),
                    "mode_l2_p95": float(z.p_rel_l2.quantile(.95)),
                    "mode_l2_max": float(z.p_rel_l2.max()),
                    "overlap_min": float(z.overlap.min()),
                    "n_ci_negative": int((z.ci_pred < 0).sum()),
                })

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "C22B_V1_PER_SEED_REGIONS.csv",
    index=False
)

full = df[df.region == "full"].copy()

full["spectral_pass"] = (
    (full.ec_mean < .02)
    & (full.ec_max < .05)
)

full["modal_pass"] = (
    (full.mode_l2_mean <= .114500)
    & (full.mode_l2_p95 <= .198526)
    & (full.mode_l2_max <= .283094)
    & (full.overlap_min >= .979908)
)

full["full_pass"] = (
    full.spectral_pass & full.modal_pass
)

full.to_csv(
    OUT / "C22B_V1_FULL_DOMAIN.csv",
    index=False
)

summary = full.groupby(
    ["budget", "w_cr"]
).agg(
    worst_ec_mean=("ec_mean", "max"),
    worst_ec_max=("ec_max", "max"),
    worst_cr_mae=("cr_mae", "max"),
    worst_cr_max=("cr_max", "max"),
    worst_ci_mae=("ci_mae", "max"),
    worst_mode_l2_mean=("mode_l2_mean", "max"),
    worst_mode_l2_max=("mode_l2_max", "max"),
    worst_overlap_min=("overlap_min", "min"),
    n_spectral_pass=("spectral_pass", "sum"),
    n_modal_pass=("modal_pass", "sum"),
    n_full_pass=("full_pass", "sum"),
).reset_index()

summary.to_csv(
    OUT / "C22B_V1_BY_CONFIGURATION.csv",
    index=False
)

# Paired comparisons against w_cr = 1,
# for the same anchor budget, seed and region.

baseline = df[df.w_cr == 1][
    ["budget", "seed", "region", "ec_mean",
     "cr_mae", "ci_mae", "mode_l2_mean"]
]

comparison = df[df.w_cr > 1].merge(
    baseline,
    on=["budget", "seed", "region"],
    suffixes=("", "_baseline"),
    validate="many_to_one"
)

for metric in (
    "ec_mean", "cr_mae", "ci_mae", "mode_l2_mean"
):
    comparison["delta_" + metric] = (
        comparison[metric]
        - comparison[metric + "_baseline"]
    )

comparison.to_csv(
    OUT / "C22B_V1_PAIRED_COMPARISON.csv",
    index=False
)

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", None)

print("\n========== FULL DOMAIN PER SEED ==========")
print(full.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

print("\n========== SUMMARY BY CONFIGURATION ==========")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

print("\n========== TARGET 43 UNSEEN POINTS ==========")

target = df[df.region == "target_43_unseen"]

print(
    target[
        ["budget", "w_cr", "seed",
         "ec_mean", "ec_max",
         "cr_mae", "mode_l2_mean"]
    ].to_string(index=False, float_format=lambda x: f"{x:.6f}")
)

print("\n========== OUTSIDE TARGET ==========")

outside = df[df.region == "outside_target"]

print(
    outside[
        ["budget", "w_cr", "seed",
         "ec_mean", "cr_mae", "mode_l2_mean"]
    ].to_string(index=False, float_format=lambda x: f"{x:.6f}")
)

print("\nC22B AGGREGATION: PASS")
