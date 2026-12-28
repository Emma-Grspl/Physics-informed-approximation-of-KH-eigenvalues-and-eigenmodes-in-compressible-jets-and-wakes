#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

R = Path("results/learning/global_pinn")
TAG = "C26_B34_wcr08_v1"
OUT = R / "FINAL_AB_B_PROJECTION_V1"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (12345, 23456, 34567)
SELECTED = 34567

anchors_path = Path(
    "assets/anchors/C26_B34_wcr08_v1/"
    "C12D_ANCHORS_B_N034.csv"
)

original_table = (
    R / "FINAL_AB_20261012_V2/"
    "FINAL_AB_PER_SEED.csv"
)

projection_module = Path(
    "code/models/kh_growth_output_projection_v1.py"
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(
                f"Existing output differs: {path}"
            )
    else:
        path.write_text(content)


def save_csv(path, df):
    save_text(path, df.to_csv(index=False))


def metrics(x, ci):
    cr_err = x.cr_pred.to_numpy() - x.cr_ref.to_numpy()
    ci_err = ci - x.ci_ref.to_numpy()

    ec = np.hypot(cr_err, ci_err) / np.maximum(
        np.hypot(x.cr_ref, x.ci_ref), 1e-15
    )

    omega_err = x.alpha.to_numpy() * ci_err

    return {
        "n": len(x),
        "spectral_mean": float(ec.mean()),
        "spectral_median": float(np.median(ec)),
        "spectral_p95": float(np.quantile(ec, .95)),
        "spectral_p99": float(np.quantile(ec, .99)),
        "spectral_max": float(ec.max()),
        "cr_mae": float(np.abs(cr_err).mean()),
        "cr_rmse": float(np.sqrt(np.mean(cr_err**2))),
        "cr_max_abs": float(np.abs(cr_err).max()),
        "cr_bias": float(cr_err.mean()),
        "ci_mae": float(np.abs(ci_err).mean()),
        "ci_rmse": float(np.sqrt(np.mean(ci_err**2))),
        "ci_max_abs": float(np.abs(ci_err).max()),
        "ci_bias": float(ci_err.mean()),
        "omega_i_mae": float(np.abs(omega_err).mean()),
        "omega_i_max_abs": float(np.abs(omega_err).max()),
        "n_negative": int((ci < 0).sum()),
        "n_zero": int((ci == 0).sum()),
        "ci_min": float(ci.min()),
        "n_spectral_gt_5pct": int((ec > .05).sum()),
        "worst_global_index": int(
            x.iloc[int(np.argmax(ec))].global_index
        ),
    }


anchors = pd.read_csv(anchors_path)
assert len(anchors) == 34
assert anchors.global_index.is_unique

ids = set(anchors.global_index.astype(int))

main = pd.read_csv(original_table)

assert len(main) == 6
assert set(main.branch) == {"A", "B"}

required = {
    "spectral_mean", "spectral_max",
    "mode_mean", "mode_p95", "mode_max",
    "overlap_min", "n_negative_full"
}
assert required.issubset(main.columns)

main["output_convention"] = np.where(
    main.branch == "B",
    "ci_projected_max_zero",
    "ci_raw",
)

main["nonnegative_pass"] = False
main["complete_output_pass"] = False

comparisons = []
clipped_points = []
provenance = []

for seed in SEEDS:

    print(f"\n========== B SEED {seed} ==========")

    run = f"B_N034_seed{seed}_steps10000"

    src = (
        R / f"{TAG}_audit" / run / "pointwise.csv"
    )

    x = pd.read_csv(src)

    assert len(x) == 5403
    assert x.global_index.is_unique
    assert np.isfinite(x[
        ["cr_ref", "ci_ref", "cr_pred", "ci_pred"]
    ].to_numpy()).all()

    # All reference growth rates must be nonnegative
    # for the projection's error monotonicity guarantee.
    assert (x.ci_ref >= 0).all()

    raw_ci = x.ci_pred.to_numpy(copy=True)
    final_ci = np.maximum(raw_ci, 0.0)

    neg = raw_ci < 0
    holdout_mask = ~x.global_index.isin(ids)

    assert int(holdout_mask.sum()) == 5369
    assert np.all(final_ci >= 0)

    raw_full = metrics(x, raw_ci)
    final_full = metrics(x, final_ci)

    h = x.loc[holdout_mask]
    raw_h = metrics(h, raw_ci[holdout_mask.to_numpy()])
    final_h = metrics(h, final_ci[holdout_mask.to_numpy()])

    for before, after in (
        (raw_full, final_full),
        (raw_h, final_h),
    ):
        for key in (
            "spectral_mean",
            "spectral_p95",
            "spectral_p99",
            "spectral_max",
            "ci_mae",
            "ci_rmse",
            "ci_max_abs",
            "omega_i_mae",
            "omega_i_max_abs",
        ):
            assert after[key] <= before[key] + 1e-12, key

        assert after["n_negative"] == 0
        assert after["cr_mae"] == before["cr_mae"]

    # Verify that the old final table really describes
    # the raw audit we are transforming.
    idx = main.index[
        (main.branch == "B") & (main.seed == seed)
    ]

    assert len(idx) == 1
    i = idx[0]

    for key in (
        "spectral_mean", "spectral_max",
        "cr_mae", "ci_mae",
    ):
        np.testing.assert_allclose(
            main.loc[i, key],
            raw_h[key],
            rtol=0,
            atol=5e-8,
        )

    assert main.loc[i, "n_negative_full"] == raw_full["n_negative"]

    # Recompute every metric affected by the change.
    for key, value in final_h.items():
        if key in main.columns:
            main.loc[i, key] = value

    main.loc[i, "n_negative_full"] = final_full["n_negative"]
    main.loc[i, "ci_min_full"] = final_full["ci_min"]

    main.loc[i, "spectral_pass"] = (
        final_h["spectral_mean"] < .02
        and final_h["spectral_max"] < .05
    )

    # Distinguish >=0 from strictly >0.
    main.loc[i, "positivity_pass"] = (
        final_full["ci_min"] > 0
    )

    main.loc[i, "nonnegative_pass"] = (
        final_full["n_negative"] == 0
    )

    main.loc[i, "complete_output_pass"] = bool(
        main.loc[i, "spectral_pass"]
        and main.loc[i, "modal_pass"]
        and main.loc[i, "nonnegative_pass"]
    )

    # Output CSV: ci_pred is now the projected value.
    # The original prediction remains available.
    y = x.copy()

    y["ci_pred_raw"] = raw_ci
    y["ci_pred"] = final_ci
    y["ci_was_projected"] = neg

    y["spectral_error_raw"] = np.hypot(
        x.cr_pred - x.cr_ref,
        raw_ci - x.ci_ref
    ) / np.hypot(x.cr_ref, x.ci_ref)

    y["spectral_error_final"] = np.hypot(
        x.cr_pred - x.cr_ref,
        final_ci - x.ci_ref
    ) / np.hypot(x.cr_ref, x.ci_ref)

    dest = OUT / run / "pointwise_projected.csv"
    save_csv(dest, y)

    corrected = y.loc[neg].copy()

    corrected["seed"] = seed
    corrected["ci_abs_error_raw"] = np.abs(
        corrected.ci_pred_raw - corrected.ci_ref
    )
    corrected["ci_abs_error_final"] = np.abs(
        corrected.ci_pred - corrected.ci_ref
    )
    corrected["was_training_anchor"] = (
        corrected.global_index.isin(ids)
    )

    clipped_points.append(corrected)

    for region, before, after in (
        ("full", raw_full, final_full),
        ("holdout", raw_h, final_h),
    ):
        row = {
            "seed": seed,
            "region": region,
            "n_corrected": (
                raw_full["n_negative"]
                if region == "full"
                else raw_h["n_negative"]
            ),
        }

        for key in before:
            row["raw_" + key] = before[key]
            row["projected_" + key] = after[key]

        comparisons.append(row)

    provenance.append({
        "seed": seed,
        "raw_audit": str(src),
        "raw_audit_sha256": sha(src),
        "projected_audit": str(dest),
        "projected_audit_sha256": sha(dest),
    })

    print("Corrected points:", int(neg.sum()))
    print("Spectral mean raw:      ", raw_h["spectral_mean"])
    print("Spectral mean projected:", final_h["spectral_mean"])
    print("Spectral max raw:       ", raw_h["spectral_max"])
    print("Spectral max projected: ", final_h["spectral_max"])
    print("ci MAE raw:             ", raw_h["ci_mae"])
    print("ci MAE projected:       ", final_h["ci_mae"])


# A remains unchanged; add its output acceptance values.
for i in main.index[main.branch == "A"]:
    main.loc[i, "nonnegative_pass"] = (
        main.loc[i, "n_negative_full"] == 0
    )
    main.loc[i, "complete_output_pass"] = bool(
        main.loc[i, "spectral_pass"]
        and main.loc[i, "modal_pass"]
        and main.loc[i, "nonnegative_pass"]
    )

cmp = pd.DataFrame(comparisons)
points = pd.concat(clipped_points, ignore_index=True)

save_csv(OUT / "B_RAW_VS_PROJECTED.csv", cmp)
save_csv(OUT / "B_CORRECTED_POINTS.csv", points)
save_csv(
    OUT / "FINAL_AB_PER_SEED_PROJECTED.csv",
    main
)
save_csv(
    OUT / "INPUT_SHA256.csv",
    pd.DataFrame(provenance)
)

selected = cmp.loc[
    (cmp.seed == SELECTED)
    & (cmp.region == "holdout")
].iloc[0]

selected_full = cmp.loc[
    (cmp.seed == SELECTED)
    & (cmp.region == "full")
].iloc[0]

selected_row = main.loc[
    (main.branch == "B")
    & (main.seed == SELECTED)
].iloc[0]

selected_points = points.loc[
    points.seed == SELECTED
].copy()

# Final selection gates.
assert len(selected_points) == 28
assert (selected_points.ci_ref > 0).all()
assert (
    selected_points.ci_ref.max() < 1e-4
)

assert selected_full["projected_n_negative"] == 0
assert selected_full["projected_n_zero"] >= 28

assert selected_row.spectral_pass
assert selected_row.modal_pass
assert selected_row.nonnegative_pass
assert selected_row.complete_output_pass

# The worst spectral point was not clipped.
worst_idx = int(selected["raw_worst_global_index"])
assert worst_idx == 4462
assert int(selected["projected_worst_global_index"]) == 4462

np.testing.assert_allclose(
    selected["raw_spectral_max"],
    selected["projected_spectral_max"],
    atol=1e-12,
    rtol=0,
)

# Verify immutable checkpoint provenance.
status_path = (
    R / f"{TAG}_audit"
    / f"B_N034_seed{SELECTED}_steps10000"
    / "status.json"
)

status = json.loads(status_path.read_text())

checkpoint = Path(status["checkpoint"])
assert checkpoint.is_file()

checkpoint_hash = sha(checkpoint)

assert checkpoint_hash == status["checkpoint_sha256"]

assert projection_module.is_file()

manifest = {
    "status": "FROZEN",
    "purpose": "C26 B34 final output projection",
    "selected_seed": SELECTED,
    "steps": 10000,
    "anchors": 34,
    "checkpoint": str(checkpoint),
    "checkpoint_sha256": checkpoint_hash,
    "projection": "ci_final = max(0, ci_raw)",
    "cr_transformation": "identity",
    "model_weights_modified": False,
    "modes_recomputed_after_projection": False,
    "pde_residual_revalidated_after_projection": False,
    "projection_module": str(projection_module),
    "projection_module_sha256": sha(projection_module),
    "holdout_points": 5369,
    "full_domain_points": 5403,
    "raw_negative_count": 28,
    "projected_negative_count": 0,
    "reference_ci_min_at_corrected_points":
        float(selected_points.ci_ref.min()),
    "reference_ci_max_at_corrected_points":
        float(selected_points.ci_ref.max()),
    "raw_spectral_mean":
        float(selected["raw_spectral_mean"]),
    "final_spectral_mean":
        float(selected["projected_spectral_mean"]),
    "raw_spectral_max":
        float(selected["raw_spectral_max"]),
    "final_spectral_max":
        float(selected["projected_spectral_max"]),
    "raw_ci_mae":
        float(selected["raw_ci_mae"]),
    "final_ci_mae":
        float(selected["projected_ci_mae"]),
    "spectral_pass": True,
    "modal_pass_on_original_modes": True,
    "nonnegative_output_pass": True,
    "input_sources": provenance,
}

save_text(
    OUT / "C26B_PROJECTED_OUTPUT_FREEZE_V1.json",
    json.dumps(manifest, indent=2) + "\n"
)

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", None)

print("\n========== FINAL B COMPARISON ==========")

columns = [
    "seed", "region", "n_corrected",
    "raw_spectral_mean", "projected_spectral_mean",
    "raw_spectral_max", "projected_spectral_max",
    "raw_ci_mae", "projected_ci_mae",
    "raw_ci_max_abs", "projected_ci_max_abs",
    "raw_n_negative", "projected_n_negative",
]

print(cmp[columns].to_string(
    index=False,
    float_format=lambda v: f"{v:.9f}",
))

print("\n========== FINAL AB TABLE ==========")

print(main[[
    "branch", "seed",
    "output_convention",
    "spectral_mean", "spectral_max",
    "cr_mae", "ci_mae",
    "mode_mean", "mode_max",
    "overlap_min",
    "n_negative_full",
    "spectral_pass", "modal_pass",
    "nonnegative_pass",
    "complete_output_pass",
]].to_string(
    index=False,
    float_format=lambda v: f"{v:.8f}"
))

print("\n========== SELECTED B CORRECTED POINTS ==========")

print(selected_points[[
    "global_index", "Mach", "alpha",
    "ci_ref", "ci_pred_raw", "ci_pred",
    "ci_abs_error_raw", "ci_abs_error_final",
    "was_training_anchor",
]].sort_values("ci_pred_raw").to_string(
    index=False,
    float_format=lambda v: f"{v:.9e}"
))

print("\nC26 B OUTPUT PROJECTION TEST: PASS")
print("C26 B PROJECTED OUTPUT FREEZE: PASS")
print("OUTPUT:", OUT)
