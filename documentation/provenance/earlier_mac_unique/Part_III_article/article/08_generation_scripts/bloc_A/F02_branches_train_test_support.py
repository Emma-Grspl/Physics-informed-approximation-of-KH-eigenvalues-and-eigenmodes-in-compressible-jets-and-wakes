from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path.home() / "Documents/Part_III_article"
SRC = ROOT / "sources_brutes"

ANALYSIS = SRC / "results/analysis"
ANCHORS = SRC / "assets/anchors"

OUT = ROOT / "article/06_assets/figures/bloc_A"
OUT.mkdir(parents=True, exist_ok=True)

V9 = (
    ANALYSIS
    / "C31_independent4000_v9"
    / "FROZEN_OFFGRID_COORDINATES_V9.csv"
)

V31 = (
    ANALYSIS
    / "C31_V31_FINAL_INDEPENDENT_V1"
    / "GEOMETRY_V31_4000.csv"
)

TEST_DIR = ANALYSIS / "C31_V19_FINAL_TEST_AB_2000_V1"

TRAIN_A = (
    ANCHORS
    / "C30j42"
    / "C30J42_ANCHORS_A_N042_V1.csv"
)

TRAIN_B_CANDIDATES = [
    ANCHORS / "C26_B34_wcr08_v1" / "C12D_ANCHORS_B_N034.csv",
    ANCHORS / "C12d" / "C12D_ANCHORS_B_N034.csv",
]

TRAIN_B = next(
    (p for p in TRAIN_B_CANDIDATES if p.is_file()),
    TRAIN_B_CANDIDATES[0],
)


def load_points(path, branch=None):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"CSV vide : {path}")

    names = {k.strip().lower(): k for k in rows[0]}

    mach_key = next(
        (names[k] for k in ("mach", "m") if k in names),
        None,
    )
    alpha_key = names.get("alpha")
    branch_key = names.get("branch")

    if mach_key is None or alpha_key is None:
        raise ValueError(
            f"Colonnes Mach/alpha absentes : {path}\n"
            f"Colonnes trouvées : {list(rows[0])}"
        )

    if branch is not None and branch_key is not None:
        rows = [
            r for r in rows
            if str(r[branch_key]).strip().upper() == branch
        ]

    if not rows:
        raise ValueError(
            f"Aucun point trouvé pour la branche {branch}: {path}"
        )

    M = np.array([float(r[mach_key]) for r in rows])
    alpha = np.array([float(r[alpha_key]) for r in rows])

    if not np.isfinite(M).all() or not np.isfinite(alpha).all():
        raise ValueError(f"Coordonnées non finies : {path}")

    return M, alpha


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 13,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 7),
    constrained_layout=True,
)

COLORS = {
    "v9": "#c5cbd2",
    "v31": "#738391",
    "test": "#1975b8",
    "train": "#ef9735",
}

for ax, branch, train_path in (
    (axes[0], "A", TRAIN_A),
    (axes[1], "B", TRAIN_B),
):
    M9, a9 = load_points(V9, branch)
    M31, a31 = load_points(V31, branch)

    Mt, at = load_points(
        TEST_DIR / f"TEST_{branch}_2000.csv",
        branch,
    )

    Ma, aa = load_points(train_path, branch)

    if len(Mt) != 2000:
        raise ValueError(
            f"TEST {branch} : {len(Mt)} points au lieu de 2000"
        )

    expected_n = 42 if branch == "A" else 34

    if len(Ma) != expected_n:
        raise ValueError(
            f"TRAIN {branch} : {len(Ma)} ancres "
            f"au lieu de {expected_n}"
        )

    # Géométrie historique V9
    ax.scatter(
        M9, a9,
        s=15,
        c=COLORS["v9"],
        alpha=0.30,
        edgecolors="none",
        zorder=1,
        rasterized=True,
    )

    # Géométrie V31
    ax.scatter(
        M31, a31,
        s=13,
        c=COLORS["v31"],
        alpha=0.27,
        edgecolors="none",
        zorder=2,
        rasterized=True,
    )

    # TEST V19
    ax.scatter(
        Mt, at,
        s=16,
        c=COLORS["test"],
        alpha=0.68,
        edgecolors="none",
        zorder=3,
        rasterized=True,
    )

    # Ancres TRAIN
    ax.scatter(
        Ma, aa,
        s=130,
        marker="*",
        c=COLORS["train"],
        edgecolors="#333333",
        linewidths=0.65,
        alpha=1,
        zorder=5,
    )

    ax.set_title(
        f"Branche {branch}",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel(r"Nombre de Mach $M$")
    ax.set_ylabel(r"Paramètre $\alpha$")
    ax.grid(alpha=0.13, linewidth=0.7)

    all_M = np.concatenate([M9, M31, Mt, Ma])
    all_a = np.concatenate([a9, a31, at, aa])

    dx = max(np.ptp(all_M) * 0.04, 0.02)
    dy = max(np.ptp(all_a) * 0.04, 0.02)

    ax.set_xlim(all_M.min() - dx, all_M.max() + dx)
    ax.set_ylim(all_a.min() - dy, all_a.max() + dy)

    print(f"\nBRANCHE {branch}")
    print("  Coordonnées V9 :", len(M9))
    print("  Coordonnées V31:", len(M31))
    print("  TEST V19       :", len(Mt))
    print("  Ancres TRAIN   :", len(Ma))

legend = [
    Line2D(
        [0], [0], marker="o", linestyle="None",
        markerfacecolor=COLORS["v9"], markeredgecolor="none",
        markersize=8, label="Coordonnées classiques V9",
    ),
    Line2D(
        [0], [0], marker="o", linestyle="None",
        markerfacecolor=COLORS["v31"], markeredgecolor="none",
        markersize=8, label="Géométrie V31",
    ),
    Line2D(
        [0], [0], marker="o", linestyle="None",
        markerfacecolor=COLORS["test"], markeredgecolor="none",
        markersize=8, label="TEST V19 (2 000 / branche)",
    ),
    Line2D(
        [0], [0], marker="*", linestyle="None",
        markerfacecolor=COLORS["train"],
        markeredgecolor="#333333",
        markersize=12, label="Ancres TRAIN (A42 / B34)",
    ),
]

fig.suptitle(
    "F02  |  Géométrie des branches et couverture TRAIN / TEST",
    fontsize=18,
    fontweight="bold",
)

fig.legend(
    handles=legend,
    loc="outside lower center",
    ncol=4,
    frameon=False,
    fontsize=10,
)

for extension in ("pdf", "png", "svg"):
    options = {"bbox_inches": "tight"}

    if extension == "png":
        options["dpi"] = 300

    path = OUT / f"F02_branches_train_test_support.{extension}"

    fig.savefig(path, **options)

    print("Export :", path)

plt.close(fig)
