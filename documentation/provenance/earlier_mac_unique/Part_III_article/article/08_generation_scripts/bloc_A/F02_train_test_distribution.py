from pathlib import Path
import csv
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Helpers
# ============================================================

def find_project_root():
    here = Path.cwd().resolve()
    candidates = [here] + list(here.parents)
    for c in candidates:
        if (c / "sources_brutes").is_dir():
            return c
    raise RuntimeError(
        "Impossible de trouver le dossier racine contenant 'sources_brutes'."
    )


def choose_existing(paths):
    for p in paths:
        if p.is_file():
            return p
    msg = "Aucun des chemins attendus n'existe :\n" + "\n".join(str(p) for p in paths)
    raise FileNotFoundError(msg)


def read_csv_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_key(row, candidates):
    keys = {k.lower(): k for k in row.keys()}
    for cand in candidates:
        if cand.lower() in keys:
            return keys[cand.lower()]
    raise KeyError(f"Colonnes introuvables parmi {candidates}. Colonnes disponibles : {list(row.keys())}")


def extract_xy(rows):
    if not rows:
        raise ValueError("CSV vide.")
    mach_key = pick_key(rows[0], ["Mach", "mach", "M"])
    alpha_key = pick_key(rows[0], ["alpha", "Alpha"])
    x = [float(r[mach_key]) for r in rows]
    y = [float(r[alpha_key]) for r in rows]
    return x, y


def count_exact_overlaps(train_x, train_y, test_x, test_y, tol=1e-12):
    overlaps = 0
    for mx, ax in zip(train_x, train_y):
        for mt, at in zip(test_x, test_y):
            if abs(mx - mt) <= tol and abs(ax - at) <= tol:
                overlaps += 1
                break
    return overlaps


def min_distance(train_x, train_y, test_x, test_y):
    dmin = float("inf")
    for mx, ax in zip(train_x, train_y):
        for mt, at in zip(test_x, test_y):
            d = math.hypot(mx - mt, ax - at)
            if d < dmin:
                dmin = d
    return dmin


# ============================================================
# Paths
# ============================================================

root = find_project_root()
src = root / "sources_brutes"

test_dir = src / "results" / "analysis" / "C31_V19_FINAL_TEST_AB_2000_V1"

test_A = test_dir / "TEST_A_2000.csv"
test_B = test_dir / "TEST_B_2000.csv"

anchor_A = choose_existing([
    src / "assets" / "anchors" / "C30j42" / "C30J42_ANCHORS_A_N042_V1.csv",
])

anchor_B = choose_existing([
    src / "assets" / "anchors" / "C26_B34_wcr08_v1" / "C12D_ANCHORS_B_N034.csv",
    src / "assets" / "anchors" / "C12d" / "C12D_ANCHORS_B_N034.csv",
])

out_dir = root / "article" / "06_assets" / "figures" / "bloc_A"
out_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# Read data
# ============================================================

rows_test_A = read_csv_rows(test_A)
rows_test_B = read_csv_rows(test_B)
rows_anchor_A = read_csv_rows(anchor_A)
rows_anchor_B = read_csv_rows(anchor_B)

x_test_A, y_test_A = extract_xy(rows_test_A)
x_test_B, y_test_B = extract_xy(rows_test_B)
x_anchor_A, y_anchor_A = extract_xy(rows_anchor_A)
x_anchor_B, y_anchor_B = extract_xy(rows_anchor_B)

# Diagnostics
overlap_A = count_exact_overlaps(x_anchor_A, y_anchor_A, x_test_A, y_test_A)
overlap_B = count_exact_overlaps(x_anchor_B, y_anchor_B, x_test_B, y_test_B)

dmin_A = min_distance(x_anchor_A, y_anchor_A, x_test_A, y_test_A)
dmin_B = min_distance(x_anchor_B, y_anchor_B, x_test_B, y_test_B)

# ============================================================
# Figure
# ============================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "legend.fontsize": 10,
})

fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), constrained_layout=True)

branch_specs = [
    {
        "ax": axes[0],
        "title": "Branche A",
        "test_x": x_test_A,
        "test_y": y_test_A,
        "anchor_x": x_anchor_A,
        "anchor_y": y_anchor_A,
        "anchor_color": "#0b8a8f",
        "n_anchor": len(x_anchor_A),
        "n_test": len(x_test_A),
        "overlap": overlap_A,
        "dmin": dmin_A,
    },
    {
        "ax": axes[1],
        "title": "Branche B",
        "test_x": x_test_B,
        "test_y": y_test_B,
        "anchor_x": x_anchor_B,
        "anchor_y": y_anchor_B,
        "anchor_color": "#c76b17",
        "n_anchor": len(x_anchor_B),
        "n_test": len(x_test_B),
        "overlap": overlap_B,
        "dmin": dmin_B,
    },
]

for spec in branch_specs:
    ax = spec["ax"]

    ax.scatter(
        spec["test_x"], spec["test_y"],
        s=14, marker="o",
        label=f"TEST V19 (n = {spec['n_test']})",
        alpha=0.55,
        linewidths=0.0,
        color="#bfc5cd",
        zorder=1,
    )

    ax.scatter(
        spec["anchor_x"], spec["anchor_y"],
        s=65, marker="o",
        label=f"Ancres TRAIN (n = {spec['n_anchor']})",
        alpha=0.98,
        linewidths=0.8,
        edgecolors="black",
        color=spec["anchor_color"],
        zorder=3,
    )

    ax.set_title(spec["title"], fontweight="bold")
    ax.set_xlabel("Mach $M$")
    ax.set_ylabel(r"Angle d'onde $\alpha$")
    ax.grid(True, alpha=0.25)

    text = (
        f"Recouvrements exacts TRAIN/TEST : {spec['overlap']}\n"
        f"Distance minimale TRAIN–TEST : {spec['dmin']:.4f}"
    )
    ax.text(
        0.02, 0.98, text,
        transform=ax.transAxes,
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="#d0d0d0")
    )

    ax.legend(loc="lower right", frameon=True)

    # Limites un peu confortables
    xs = spec["test_x"] + spec["anchor_x"]
    ys = spec["test_y"] + spec["anchor_y"]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    dx = 0.04 * (xmax - xmin if xmax > xmin else 1.0)
    dy = 0.06 * (ymax - ymin if ymax > ymin else 1.0)
    ax.set_xlim(xmin - dx, xmax + dx)
    ax.set_ylim(ymin - dy, ymax + dy)

fig.suptitle(
    "F02  |  Répartition des données d’entraînement et d’évaluation",
    fontsize=20,
    fontweight="bold",
)

fig.text(
    0.5, 0.01,
    "Les points TEST V19 sont disjoints des ancres TRAIN pour les deux branches.",
    ha="center",
    fontsize=11,
)

pdf_path = out_dir / "F02_train_test_distribution.pdf"
png_path = out_dir / "F02_train_test_distribution.png"
svg_path = out_dir / "F02_train_test_distribution.svg"

fig.savefig(pdf_path, bbox_inches="tight")
fig.savefig(png_path, dpi=300, bbox_inches="tight")
fig.savefig(svg_path, bbox_inches="tight")
plt.close(fig)

print("F02 créée :")
print(" -", pdf_path)
print(" -", png_path)
print(" -", svg_path)
