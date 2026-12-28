"""Shared ARTICLE_JET_SILLAGE publication graphics contract."""
from __future__ import annotations
from pathlib import Path
from typing import Iterable
import matplotlib as mpl
import matplotlib.pyplot as plt

FONT_FAMILY = "DejaVu Sans"
FIGURE_DPI = 360
COLORS = {
    "classical_reference": "#000000",
    "pinn_branch_a": "#D94F91",
    "pinn_branch_b": "#6A4C93",
    "nearest_anchor_shooting": "#29934A",
    "idw_shooting": "#C9A000",
    "random_shooting": "#D62728",
    "pinn_seeded_branch_a": "#D94F91",
    "pinn_seeded_branch_b": "#6A4C93",
}
RC_PARAMS = {
    "font.family": FONT_FAMILY,
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 20,
    "figure.titlesize": 20,
    "lines.linewidth": 2.2,
    "lines.markersize": 7.0,
    "axes.linewidth": 1.0,
    "savefig.dpi": FIGURE_DPI,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "dejavusans",
}

def apply_publication_style() -> None:
    mpl.rcParams.update(RC_PARAMS)

PANEL_LABEL_X = -0.12
PANEL_LABEL_Y = 1.03

def add_panel_label(ax, label: str) -> None:
    ax.text(PANEL_LABEL_X, PANEL_LABEL_Y, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=15, fontweight="bold", clip_on=False)

def export_figure(figure, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf", "svg"):
        path = stem.with_suffix(f".{ext}")
        figure.savefig(path, dpi=FIGURE_DPI if ext == "png" else None, bbox_inches="tight", facecolor="white")
        paths.append(path)
    plt.close(figure)
    return paths
