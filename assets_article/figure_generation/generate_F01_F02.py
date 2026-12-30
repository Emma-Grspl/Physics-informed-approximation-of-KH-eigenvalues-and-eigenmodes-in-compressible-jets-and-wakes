from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get('ARTICLE_JET_SILLAGE_ROOT', Path(__file__).resolve().parents[2])).resolve()
OUT = Path(os.environ.get('ARTICLE_JET_SILLAGE_OUTPUT', ROOT / 'assets_article/generated')).resolve()
SCRIPT_DIR = ROOT / 'assets_article/figure_generation'
SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
WRITE_SHARED_STYLE = os.environ.get('ARTICLE_JET_SILLAGE_WRITE_SHARED_STYLE', '0') == '1'

STYLE_PY = r'''"""Shared ARTICLE_JET_SILLAGE publication graphics contract."""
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
'''
if WRITE_SHARED_STYLE:
    (SCRIPT_DIR / 'jet_sillage_style.py').write_text(STYLE_PY, encoding='utf-8')

STYLE_GUIDE = '''# ARTICLE_JET_SILLAGE figure style guide

This guide is the shared contract for the generated jet/sillage figures. ARTICLE_KH is used as a read-only visual reference; no ARTICLE_KH file is modified.

## Typography and export

- DejaVu Sans.
- Axis labels: 18 pt; tick labels: 15 pt; legends: 20 pt.
- Curves: 2.2 pt; markers: 7 pt.
- White background and English scientific annotations.
- PNG exports at 360 dpi; PDF and SVG are vector exports. PDF uses TrueType font embedding and SVG preserves text.
- Every figure and panel has a `_titled` and `_notitle` version generated from the same source and script. The `_notitle` version has no figure-level title or suptitle and is intended for the manuscript.

## Palette

| semantic role | hex | line/marker use |
|---|---|---|
| Classical reference | `#000000` | solid, no marker |
| PINN branch A | `#D94F91` | dashed, circle/diamond as needed |
| PINN branch B | `#6A4C93` | dashed, circle/diamond as needed |
| Nearest-anchor shooting | `#29934A` | dash-dot, triangle |
| IDW shooting | `#C9A000` | dash-dot, square |
| Random shooting | `#D62728` | dash-dot, cross |
| PINN-seeded branch A | `#D94F91` | dashed, diamond |
| PINN-seeded branch B | `#6A4C93` | dashed, diamond |

Continuous scalar fields use perceptually uniform scientific colormaps (`viridis` for phase-speed components and `magma` for growth-rate panels). Comparable panels share color limits within each physical quantity. P2 certified points are plotted directly; no interpolation or extrapolation is used.

## Generated asset layout

`generated/F01/` and `generated/F02/` contain composite triplets and a `panels/` subdirectory with individual panel triplets. `figure_generation/generate_F01_F02.py` is the reproducible generator and `jet_sillage_style.py` centralizes all style constants.
'''
if WRITE_SHARED_STYLE:
    (ROOT / 'assets_article/FIGURE_STYLE_GUIDE.md').write_text(STYLE_GUIDE, encoding='utf-8')

from sys import path as sys_path
sys_path.insert(0, str(SCRIPT_DIR))
from jet_sillage_style import COLORS, apply_publication_style, export_figure  # noqa: E402

apply_publication_style()

PANEL_LABEL_X = -0.12
PANEL_LABEL_Y = 1.03

def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def add_panel_label(ax, label: str) -> None:
    ax.text(PANEL_LABEL_X, PANEL_LABEL_Y, label, transform=ax.transAxes, ha='left', va='bottom',
            fontsize=15, fontweight='bold', clip_on=False)
def finish_axes(ax):
    ax.grid(True, alpha=0.18, linewidth=0.6)
    ax.set_facecolor('white')

def selected_modes():
    modes = {}
    for branch in 'AB':
        p = ROOT / f'results/classical_references/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL/MODES_{branch}_1000.npz'
        z = np.load(p)
        idx = int(np.argmin(z['sample_id']))
        modes[branch] = {
            'sample_id': z['sample_id'][idx],
            'y': z['y'],
            'p_real': z['p_real'][idx],
            'p_imag': z['p_imag'][idx],
        }
    spectrum = read_csv(ROOT / 'results/classical_references/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL/SPECTRUM_CERTIFIED.csv')
    by_id = {int(r['sample_id']): r for r in spectrum}
    for branch, mode in modes.items():
        row = by_id[int(mode['sample_id'])]
        mode.update({k: float(row[k]) for k in ('Mach','alpha','cr','ci')})
    return modes

def normalized(a):
    a = np.asarray(a)
    m = np.max(np.abs(a))
    return a / m if m else a

def f01_panel(panel: int, titled: bool):
    modes = selected_modes(); y = np.linspace(-15, 15, 751); jet = 1.0 / np.cosh(y) ** 2; wake = 1.0 - jet
    if panel not in (1, 2, 3): raise ValueError('F01 has exactly three panels')
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    if panel == 1:
        ax.plot(y, jet, color=COLORS['classical_reference'], lw=2.2, label='Bickley jet')
        ax.plot(y, wake, color=COLORS['classical_reference'], lw=2.2, ls='--', label='Bickley wake')
        ax.set_xlabel(r'$y$'); ax.set_ylabel(r'$U(y)$'); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.20), frameon=False, fontsize=10, ncol=2)
        if titled: ax.set_title('Bickley base-flow profiles')
        add_panel_label(ax, '(a)')
    elif panel == 2:
        m = modes['A']; p = normalized(m['p_real'])
        ax.plot(m['y'], p, color=COLORS['classical_reference'], lw=2.2, label='classical pressure, branch A (odd)')
        ax.axhline(0, color='0.5', lw=0.8); ax.set_xlabel(r'$y$'); ax.set_ylabel(r'$\Re[p(y)]/\max|p|$')
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.20), frameon=False, fontsize=10, ncol=1)
        if titled: ax.set_title('Classical pressure mode, branch A')
        add_panel_label(ax, '(b)')
    else:
        m = modes['B']; p = normalized(m['p_real'])
        ax.plot(m['y'], p, color=COLORS['classical_reference'], lw=2.2, label='classical pressure, branch B (even)')
        ax.axhline(0, color='0.5', lw=0.8); ax.set_xlabel(r'$y$'); ax.set_ylabel(r'$\Re[p(y)]/\max|p|$')
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.20), frameon=False, fontsize=10, ncol=1)
        if titled: ax.set_title('Classical pressure mode, branch B')
        add_panel_label(ax, '(c)')
    finish_axes(ax)
    if titled: fig.suptitle('Base flows and symmetry of the eigenmodes', y=1.08)
    fig.subplots_adjust(bottom=.25, top=.84 if titled else .94); return fig
def f01_composite(titled: bool):
    modes = selected_modes(); y = modes['A']['y']; jet = 1/np.cosh(y)**2; wake = 1-jet
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=False)
    axes[0].plot(y, jet, color=COLORS['classical_reference'], label='Bickley jet'); axes[0].plot(y, wake, color=COLORS['classical_reference'], ls='--', label='Bickley wake')
    axes[0].set(xlabel=r'$y$', ylabel=r'$U(y)$'); add_panel_label(axes[0], '(a)')
    for ax, branch, parity, panel_label in [(axes[1],'A','odd','(b)'),(axes[2],'B','even','(c)')]:
        m=modes[branch]; p=normalized(m['p_real'])
        ax.plot(m['y'],p,color=COLORS['classical_reference'],lw=2.2,label=f'classical pressure, branch {branch}')
        ax.axhline(0,color='0.5',lw=0.8); ax.set(xlabel=r'$y$',ylabel=r'$\Re[p(y)]/\max|p|$')
        add_panel_label(ax,panel_label)
    for ax in axes: finish_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=COLORS['classical_reference'], lw=2.2, label='classical pressure, branch A'), plt.Line2D([], [], color=COLORS['classical_reference'], lw=2.2, label='classical pressure, branch B')]
    fig.legend(handles, ['Bickley jet', 'Bickley wake', 'classical pressure, branch A', 'classical pressure, branch B'], loc='lower center', bbox_to_anchor=(.5, .005), frameon=False, fontsize=10, ncol=4)
    if titled: fig.suptitle('Base flows and symmetry of the eigenmodes', fontsize=20, y=1.06)
    fig.subplots_adjust(top=.86 if titled else .94, bottom=.18, left=.055, right=.985, wspace=.28)
    return fig
def f02_rows():
    rows = read_csv(ROOT / 'results/classical_references/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL/SPECTRUM_CERTIFIED.csv')
    for r in rows:
        for k in ('Mach','alpha','cr','ci'): r[k]=float(r[k])
        r['omega_i']=r['alpha']*r['ci']
    return rows

def f02_panel(index: int, titled: bool):
    rows=f02_rows(); branch='A' if index<=3 else 'B'; metric_idx=(index-1)%3; metrics=[('cr',r'$c_r$','viridis'),('ci',r'$c_i$','magma'),('omega_i',r'$\omega_i=\alpha c_i$','magma')]
    key,label,cmap=metrics[metric_idx]; vals=np.array([r[key] for r in rows]); vmin=float(np.nanmin(vals)); vmax=float(np.nanmax(vals)); subset=[r for r in rows if r['branch']==branch]
    fig,ax=plt.subplots(figsize=(5.2,4.0)); sc=ax.scatter([r['Mach'] for r in subset],[r['alpha'] for r in subset],c=[r[key] for r in subset],cmap=cmap,vmin=vmin,vmax=vmax,s=18,edgecolors='none')
    ax.set(xlabel='Mach number $M$',ylabel=(r'Branch A: $\alpha\in[0,2.05]$' if branch=='A' else r'Branch B: $\alpha\in[0,1.10]$')); ax.set_xlim(0,1.95); ax.set_ylim(0,2.05 if branch=='A' else 1.10)
    if titled: ax.set_title(f'Branch {branch}: {label}')
    add_panel_label(ax,['(a)','(b)','(c)','(d)','(e)','(f)'][index-1]); cb=fig.colorbar(sc,ax=ax,pad=.02); cb.set_label(label); finish_axes(ax); fig.tight_layout(); return fig
def f02_composite(titled: bool):
    rows=f02_rows(); metrics=[('cr',r'$c_r$','viridis'),('ci',r'$c_i$','magma'),('omega_i',r'$\omega_i=\alpha c_i$','magma')]
    fig,axes=plt.subplots(2,3,figsize=(15.4,8.8),constrained_layout=True); allvals={k:np.array([r[k] for r in rows]) for k,_,_ in metrics}; labels=['(a)','(b)','(c)','(d)','(e)','(f)']
    for j,(key,label,cmap) in enumerate(metrics):
        vmin=float(allvals[key].min()); vmax=float(allvals[key].max()); mappables=[]
        for i,branch in enumerate(('A','B')):
            subset=[r for r in rows if r['branch']==branch]; ax=axes[i,j]; sc=ax.scatter([r['Mach'] for r in subset],[r['alpha'] for r in subset],c=[r[key] for r in subset],cmap=cmap,vmin=vmin,vmax=vmax,s=18,edgecolors='none'); mappables.append(sc); ax.set_xlim(0,1.95); ax.set_ylim(0,2.05 if branch=='A' else 1.10); add_panel_label(ax,labels[i*3+j]); finish_axes(ax)
            if i==1: ax.set_xlabel('Mach number $M$')
            if j==0: ax.set_ylabel(('Branch A\n$\\alpha\\in[0,2.05]$' if i==0 else 'Branch B\n$\\alpha\\in[0,1.10]$'))
        cb=fig.colorbar(mappables[0],ax=axes[:,j],pad=.025,shrink=.93); cb.set_label(label); fig.text((j+0.5)/3,0.955,label,ha='center',va='top',fontsize=18)
    if titled: fig.suptitle('Certified classical spectra on the P2 test domains',fontsize=20, y=1.02)
    return fig
def write_provenance():
    texts = {
        'F01': r'''# F01 provenance and proposed caption

Sources: `code/campaigns/PARTIII_P1_V3_FULL_V1/runtime/code/src/base_flows/profiles.py`, P2 modes `results/classical_references/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL/MODES_A_1000.npz` and `MODES_B_1000.npz`, and `SPECTRUM_CERTIFIED.csv`. Deterministic T06 examples are the smallest certified P2 sample IDs (`10000` for A, `11200` for B), fixed mode index 0: branch A has M=0.0113179513 and alpha=0.4309339993; branch B has M=0.3610031423 and alpha=0.5697034328. Curves use the mathematical normalization \$\Re[p(y)]/\max|p|\$.

Proposed caption: *Bickley jet and wake profiles and deterministic classical pressure-mode examples. The selected P2 references are black solid curves for branch A (odd convention; M=0.0113179513, alpha=0.4309339993) and branch B (even convention; M=0.3610031423, alpha=0.5697034328); jet and wake profiles use distinct line styles. Parity labels state the branch convention and do not provide an independent validation; no reflected curves are shown.*
''',
        'F02': '''# F02 provenance and proposed caption

Source: `results/classical_references/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL/SPECTRUM_CERTIFIED.csv` (2,000 certified P2 references). Points use recorded `(Mach, alpha)` coordinates and recorded `cr`, `ci`, with derived `omega_i=alpha*ci`; no interpolation or extrapolation is applied. Each column uses one colorbar with common A/B normalization.

Proposed caption: *Certified classical spectra on the P2 test domains. Rows show branches A and B; columns show c_r, c_i, and omega_i=alpha c_i. Only certified P2 points are shown; unsupported regions remain blank.*
'''}
    for figid, body in texts.items():
        d=OUT/figid; d.mkdir(parents=True,exist_ok=True); (d/'PROVENANCE.md').write_text(body,encoding='utf-8')

def main():
    write_provenance()
    for figid, composite, panel_count, builder in [('F01',f01_composite,3,f01_panel),('F02',f02_composite,6,f02_panel)]:
        d=OUT/figid; pdir=d/'panels'; pdir.mkdir(parents=True,exist_ok=True)
        if figid == 'F01':
            for old in pdir.glob('F01_P04_*'):
                old.unlink()
        for titled in (True,False):
            suffix='titled' if titled else 'notitle'
            export_figure(composite(titled), d/f'{figid}_{suffix}')
            for idx in range(1,panel_count+1):
                export_figure(builder(idx,titled), pdir/f'{figid}_P{idx:02d}_{suffix}')
    print('Generated F01 and F02 composites and panels in',OUT)

if __name__ == '__main__': main()
