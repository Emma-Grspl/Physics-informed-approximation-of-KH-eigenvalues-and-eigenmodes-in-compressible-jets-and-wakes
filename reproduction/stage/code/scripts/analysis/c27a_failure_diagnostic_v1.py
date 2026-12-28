#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

R = Path("results/learning/global_pinn")
OUT = R / "C27A_FAILURE_DIAGNOSTIC_V1"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (12345, 23456, 34567)

anchor_file = Path(
    "assets/anchors/C12d/C12D_ANCHORS_A_N030.csv"
)

anchors = pd.read_csv(anchor_file)
anchor_ids = set(anchors.global_index.astype(int))

assert len(anchor_ids) == 30

all_points = []
all_regions = []
all_negatives = []
all_worst = []
failure_sets = {}

for seed in SEEDS:
    run = f"A_N030_seed{seed}_steps10000"

    old = pd.read_csv(
        R / "C16_v5_full_domain_results"
        / run / "pointwise.csv"
    ).sort_values("global_index").reset_index(drop=True)

    new = pd.read_csv(
        R / "C27A_spectral_v1_audit"
        / run / "pointwise.csv"
    ).sort_values("global_index").reset_index(drop=True)

    assert len(old) == len(new) == 3809

    assert old.global_index.equals(new.global_index)

    for col in ("Mach", "alpha", "cr_ref", "ci_ref"):
        np.testing.assert_allclose(
            old[col], new[col],
            rtol=0, atol=1e-12,
        )

    z = new.copy()

    z = z.loc[
        ~z.global_index.isin(anchor_ids)
    ].copy()

    assert len(z) == 3779

    old_h = old.loc[
        ~old.global_index.isin(anchor_ids)
    ].copy()

    z["seed"] = seed

    z["dcr"] = z.cr_pred - z.cr_ref
    z["dci"] = z.ci_pred - z.ci_ref

    z["ec"] = np.hypot(z.dcr, z.dci) / np.maximum(
        np.hypot(z.cr_ref, z.ci_ref), 1e-15
    )

    z["ec_C16"] = np.hypot(
        old_h.cr_pred.to_numpy() - z.cr_ref.to_numpy(),
        old_h.ci_pred.to_numpy() - z.ci_ref.to_numpy()
    ) / np.maximum(
        np.hypot(z.cr_ref, z.ci_ref), 1e-15
    )

    z["ci_error_fraction"] = (
        z.dci**2 /
        np.maximum(z.dcr**2 + z.dci**2, 1e-30)
    )

    z["ci_projected"] = np.maximum(z.ci_pred, 0)

    z["ec_projected"] = np.hypot(
        z.dcr,
        z.ci_projected - z.ci_ref
    ) / np.maximum(
        np.hypot(z.cr_ref, z.ci_ref), 1e-15
    )

    failure_sets[seed] = set(
        z.loc[z.ec > .05, "global_index"].astype(int)
    )

    all_points.append(z)

    all_worst.append(z.nlargest(20, "ec"))

    neg = z.loc[z.ci_pred < 0].copy()
    all_negatives.append(neg)

    bands = pd.cut(
        z.alpha,
        [-np.inf, .005, .02, .05, .1,
         .2, .5, 1., np.inf]
    )

    for band, group in z.groupby(bands, observed=True):
        all_regions.append({
            "seed": seed,
            "alpha_band": str(band),
            "n": len(group),
            "C16_mean": group.ec_C16.mean(),
            "C27_mean": group.ec.mean(),
            "C27_p95": group.ec.quantile(.95),
            "C27_max": group.ec.max(),
            "C27_n_gt5": int((group.ec > .05).sum()),
            "cr_mae": group.dcr.abs().mean(),
            "ci_mae": group.dci.abs().mean(),
            "ci_bias": group.dci.mean(),
            "ci_error_fraction":
                group.ci_error_fraction.mean(),
        })

    print(f"\n========== C27 SEED {seed} ==========")
    print("Spectral mean:", z.ec.mean())
    print("Spectral max :", z.ec.max())
    print("Number >5%  :", (z.ec > .05).sum())

    print("After ci projection:")
    print("Spectral mean:", z.ec_projected.mean())
    print("Spectral max :", z.ec_projected.max())
    print("Number >5%  :", (z.ec_projected > .05).sum())

    print("\nNegative ci:")
    if len(neg):
        print(neg[[
            "global_index", "Mach", "alpha",
            "ci_ref", "ci_pred", "dci", "ec"
        ]].to_string(index=False))
    else:
        print("None")

    print("\nPoint 1:")
    p = z.loc[z.global_index == 1]

    print(p[[
        "global_index", "Mach", "alpha",
        "cr_ref", "cr_pred",
        "ci_ref", "ci_pred",
        "dcr", "dci",
        "ec", "ci_error_fraction"
    ]].to_string(index=False))

    if len(p) == 1:
        M0 = float(p.iloc[0].Mach)

        near = (
            z.loc[np.isclose(z.Mach, M0)]
            .sort_values("alpha")
            .head(12)
        )

        print("\nFirst alpha points at same Mach:")
        print(near[[
            "global_index", "alpha",
            "cr_ref", "cr_pred",
            "ci_ref", "ci_pred",
            "ec"
        ]].to_string(index=False))


points = pd.concat(all_points, ignore_index=True)
regions = pd.DataFrame(all_regions)
worst = pd.concat(all_worst, ignore_index=True)
negatives = pd.concat(all_negatives, ignore_index=True)

common = set.intersection(*failure_sets.values())
union = set.union(*failure_sets.values())

print("\n========== CROSS-SEED FAILURES ==========")
print("Failing in all three seeds:", len(common))
print("Failing in at least one seed:", len(union))
print("Common indices:", sorted(common)[:100])

print("\n========== ALPHA REGIONAL COMPARISON ==========")

print(regions.to_string(
    index=False,
    float_format=lambda v: f"{v:.8f}"
))

print("\n========== WORST ERRORS ==========")

print(worst.groupby("seed").head(10)[[
    "seed", "global_index",
    "Mach", "alpha",
    "cr_ref", "cr_pred",
    "ci_ref", "ci_pred",
    "dcr", "dci",
    "ec", "ci_error_fraction"
]].to_string(
    index=False,
    float_format=lambda v: f"{v:.8f}"
))


def write_safe(name, frame):
    p = OUT / name
    content = frame.to_csv(index=False)

    if p.exists():
        if p.read_text() != content:
            raise RuntimeError(
                f"Refusing changed output: {p}"
            )
    else:
        p.write_text(content)


write_safe("C27_REGIONS.csv", regions)
write_safe("C27_WORST_POINTS.csv", worst)
write_safe("C27_NEGATIVE_CI.csv", negatives)

write_safe(
    "C27_COMMON_FAILURES.csv",
    points.loc[
        points.global_index.isin(common)
    ].sort_values(["global_index", "seed"])
)

print("\nC27 FAILURE DIAGNOSTIC: PASS")
print("Output:", OUT)
