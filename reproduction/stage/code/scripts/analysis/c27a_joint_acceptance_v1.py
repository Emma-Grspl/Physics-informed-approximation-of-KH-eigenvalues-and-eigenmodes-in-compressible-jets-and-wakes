#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

R = Path("results/learning/global_pinn")
OUT = R / "C27A_JOINT_ACCEPTANCE_V1"
OUT.mkdir(parents=True, exist_ok=True)

anchors = pd.read_csv(
    "assets/anchors/C12d/C12D_ANCHORS_A_N030.csv"
)
ids = set(anchors.global_index.astype(int))
assert len(ids) == 30

summary, worst, regions, anchor_report = [], [], [], []


def metric_name(columns, candidates, fragment):
    for name in candidates:
        if name in columns:
            return name
    matches = [c for c in columns if fragment in c.lower()]
    if len(matches) == 1:
        return matches[0]
    raise RuntimeError(
        f"Ambiguous {fragment} columns: {matches}"
    )


for seed in (12345, 23456, 34567):
    run = f"A_N030_seed{seed}_steps10000"

    base = pd.read_csv(
        R / "C16_v5_full_domain_results"
        / run / "pointwise.csv"
    ).set_index("global_index")

    modal = pd.read_csv(
        R / "C27A_spectral_v1_modal_audit"
        / run / "pointwise.csv"
    ).set_index("global_index")

    spectral = pd.read_csv(
        R / "C27A_spectral_v1_audit"
        / run / "pointwise.csv"
    ).set_index("global_index")

    for x in (base, modal, spectral):
        assert len(x) == 3809
        assert x.index.is_unique

    assert (
        set(base.index)
        == set(modal.index)
        == set(spectral.index)
    )

    modal = modal.sort_index()
    base = base.loc[modal.index]
    spectral = spectral.loc[modal.index]

    for col in ("Mach", "alpha", "cr_ref", "ci_ref"):
        np.testing.assert_allclose(
            base[col], modal[col], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            spectral[col], modal[col], rtol=0, atol=1e-10
        )

    for col in ("cr_pred", "ci_pred"):
        np.testing.assert_allclose(
            spectral[col], modal[col],
            rtol=1e-8, atol=1e-10,
            err_msg=f"C27 prediction mismatch: {col}"
        )

    col_l2 = metric_name(
        modal.columns,
        (
            "p_rel_l2",
            "p_rel_l2_phase_invariant",
            "mode_rel_l2",
            "modal_rel_l2",
        ),
        "rel_l2",
    )

    col_overlap = metric_name(
        modal.columns,
        ("overlap", "overlap_abs", "p_overlap"),
        "overlap",
    )

    assert col_l2 in base and col_overlap in base

    h = modal.loc[~modal.index.isin(ids)].copy()
    old = base.loc[h.index]

    assert len(h) == 3779

    ec = np.hypot(
        h.cr_pred - h.cr_ref,
        h.ci_pred - h.ci_ref
    ) / np.maximum(
        np.hypot(h.cr_ref, h.ci_ref), 1e-15
    )

    mode = h[col_l2]
    mode_full = modal[col_l2]

    assert np.isfinite(ec).all()
    assert np.isfinite(mode_full).all()
    assert np.isfinite(modal[col_overlap]).all()

    summary.append({
        "seed": seed,
        "n_holdout": len(h),
        "spectral_mean": ec.mean(),
        "spectral_max": ec.max(),
        "n_spectral_gt5": int((ec >= .05).sum()),
        "C16_modal_mean": old[col_l2].mean(),
        "C16_modal_max": old[col_l2].max(),
        "C27_modal_mean": mode.mean(),
        "C27_modal_max_holdout": mode.max(),
        "C27_modal_max_full": mode_full.max(),
        "n_modal_ge7": int((mode >= .07).sum()),
        "C27_overlap_min": h[col_overlap].min(),
        "ci_negative_full": int(
            (modal.ci_pred < 0).sum()
        ),
        "spectral_pass": bool(
            ec.mean() < .02 and ec.max() < .05
        ),
        "modal_pass": bool(mode.max() < .07),
        "positivity_pass": bool(
            (modal.ci_pred >= 0).all()
        ),
    })

    z = h.nlargest(12, col_l2).copy()
    z["seed"] = seed
    z["global_index"] = z.index
    z["C16_modal_l2"] = old.loc[z.index, col_l2]
    z["C27_modal_l2"] = z[col_l2]

    worst.append(z[[
        "seed", "global_index", "Mach", "alpha",
        "cr_ref", "ci_ref",
        "C16_modal_l2", "C27_modal_l2",
        col_overlap
    ]].rename(columns={
        col_overlap: "C27_overlap"
    }))

    for dimension, cuts in (
        ("alpha", [-np.inf, .005, .02, .05, .1, .5, np.inf]),
        ("Mach", [-np.inf, .5, 1., 1.5, np.inf]),
    ):
        bands = pd.cut(h[dimension], cuts)

        for band, q in h.groupby(bands, observed=True):
            regions.append({
                "seed": seed,
                "dimension": dimension,
                "band": str(band),
                "n": len(q),
                "C16_modal_mean":
                    old.loc[q.index, col_l2].mean(),
                "C27_modal_mean": q[col_l2].mean(),
                "C27_modal_max": q[col_l2].max(),
                "n_modal_ge7":
                    int((q[col_l2] >= .07).sum()),
            })

    a = modal.loc[sorted(ids)].copy()

    a["seed"] = seed
    a["global_index"] = a.index
    a["g_ref"] = a.ci_ref / np.sqrt(a.alpha)
    a["g_pred"] = a.ci_pred / np.sqrt(a.alpha)
    a["g_rel_error"] = (
        (a.g_pred - a.g_ref)
        / np.maximum(np.abs(a.g_ref), 1e-15)
    )

    anchor_report.append(a.loc[a.alpha <= .1, [
        "seed", "global_index", "Mach", "alpha",
        "ci_ref", "ci_pred", "g_ref", "g_pred",
        "g_rel_error", col_l2
    ]])


def save(filename, df):
    p = OUT / filename
    content = df.to_csv(index=False)
    if p.exists():
        if p.read_text() != content:
            raise RuntimeError(
                f"Existing report differs: {p}"
            )
    else:
        p.write_text(content)


s = pd.DataFrame(summary)
w = pd.concat(worst, ignore_index=True)
r = pd.DataFrame(regions)
a = pd.concat(anchor_report, ignore_index=True)

s["all_pass"] = (
    s.spectral_pass
    & s.modal_pass
    & s.positivity_pass
)

save("ACCEPTANCE_BY_SEED.csv", s)
save("WORST_MODAL_POINTS.csv", w)
save("MODAL_REGIONS.csv", r)
save("LOW_ALPHA_ANCHORS.csv", a)

pd.set_option("display.width", 230)
pd.set_option("display.max_columns", None)

print("\n========== ACCEPTANCE ==========")
print(s.to_string(
    index=False,
    float_format=lambda x: f"{x:.7f}"
))

print("\n========== WORST MODAL POINTS ==========")
print(w.groupby("seed").head(8).to_string(
    index=False,
    float_format=lambda x: f"{x:.7f}"
))

print("\n========== MODAL REGIONS ==========")
print(r.to_string(
    index=False,
    float_format=lambda x: f"{x:.7f}"
))

print("\n========== LOW-ALPHA ANCHORS ==========")
print(a.to_string(
    index=False,
    float_format=lambda x: f"{x:.7f}"
))

print("\nC27 JOINT ACCEPTANCE AUDIT: PASS")
print("Output:", OUT)
