#!/usr/bin/env python3
"""Nouveau TEST géométrique, stratifié en aire sur le support C11 A/B.

Aucun solveur appelé; aucun checkpoint utilisé; aucun original modifié.
Les coordonnées sont des propositions à valider classiquement AVANT usage comme TEST.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

ROOT = Path.home() / 'Documents' / 'Part_III_article'
SRC = ROOT / 'sources_brutes'
OUT = ROOT / 'article' / '06_assets' / 'data' / 'TEST_BRANCH_UNIFORM_V1'
FIGDIR = ROOT / 'article' / '06_assets' / 'figures' / 'bloc_A'
N = 2000
POOL = 200_000
SEED = 20261116
# Critères conservateurs de continuité du nuage C11; ajustables seulement
# après contrôle du tracé des branches, pas en vue d'augmenter artificiellement la surface.
ALPHA_GAP_FACTOR = 6.0
MACH_GAP_FACTOR = 1.8


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def csv_data(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        raise RuntimeError(f'CSV vide : {path}')
    return rows


def floats(rows, name):
    if name not in rows[0]:
        raise RuntimeError(f'Colonne {name} absente; colonnes : {list(rows[0])}')
    result = []
    for r in rows:
        try:
            result.append(float(r[name]))
        except (ValueError, TypeError):
            result.append(float('nan'))
    return np.asarray(result)


def anchor_path(branch):
    if branch == 'A':
        return SRC / 'assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv'
    possible = [
        SRC / 'assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv',
        SRC / 'assets/anchors/C12d/C12D_ANCHORS_B_N034.csv',
    ]
    return next((p for p in possible if p.is_file()), possible[0])


def select_spaced_points(candidates, train, n, rng, scale):
    """Répartition par cellules d'aire égale via bissection médiane alternée."""
    picked = []
    groups = [(np.arange(len(candidates)), n, 0)]
    while groups:
        indices, count, depth = groups.pop()
        if count == 1:
            # Évite toutes les ancres TRAIN avec une marge normalisée contrôlée.
            options = indices[rng.permutation(len(indices))]
            got = None
            for j in options:
                z = (candidates[j] - train) / scale
                if np.min(np.sum(z * z, axis=1)) > 1e-8:
                    got = j
                    break
            if got is None:
                raise RuntimeError('Impossible de sélectionner un point éloigné de TRAIN')
            picked.append(candidates[got])
            continue
        axis = depth % 2
        left = count // 2
        cut = round(len(indices) * left / count)
        if cut < 1 or cut >= len(indices):
            raise RuntimeError('Pool insuffisant pour la stratification')
        order = np.argpartition(candidates[indices, axis], cut)
        groups.append((indices[order[cut:]], count - left, depth + 1))
        groups.append((indices[order[:cut]], left, depth + 1))
    arr = np.asarray(picked)
    return arr[np.lexsort((arr[:, 1], arr[:, 0]))]


def build_branch(branch, rng):
    path = SRC / f'classical_ref/spectral/C11/reference_jet_branch{branch}_full.csv'
    anch = anchor_path(branch)
    rows, training = csv_data(path), csv_data(anch)
    m, a = floats(rows, 'Mach'), floats(rows, 'alpha')
    cr, ci = floats(rows, 'cr_final'), floats(rows, 'ci_final')
    valid = np.isfinite(m) & np.isfinite(a) & np.isfinite(cr) & np.isfinite(ci) & (ci > 0)
    points = np.unique(np.column_stack((m[valid], a[valid])), axis=0)
    if len(points) < 20:
        raise RuntimeError(f'C11 {branch}: trop peu de points instables de référence')

    train = np.column_stack((floats(training, 'Mach'), floats(training, 'alpha')))
    expected = 42 if branch == 'A' else 34
    if len(train) != expected or not np.isfinite(train).all():
        raise RuntimeError(f'Ancres TRAIN {branch}: {len(train)} au lieu de {expected}')

    # Espacements réels des coupes à Mach constant dans C11 : ne pas
    # joindre deux régions séparées par un intervalle alpha non documenté.
    mach_round = np.round(points[:, 0], 8)
    mach_values = np.unique(mach_round)
    local_alpha_steps = []
    for mv in mach_values:
        vals = np.sort(points[mach_round == mv, 1])
        if len(vals) >= 4:
            delta = np.diff(vals)
            local_alpha_steps.extend(delta[delta > 1e-9])
    if len(mach_values) < 2 or len(local_alpha_steps) < 5:
        raise RuntimeError(f'C11 {branch}: pas assez de coupes spectrales pour estimer le support 2D')
    alpha_gap = ALPHA_GAP_FACTOR * float(np.percentile(local_alpha_steps, 75))
    m_diffs = np.diff(np.sort(mach_values))
    m_gap = MACH_GAP_FACTOR * float(np.percentile(m_diffs, 75))
    if m_gap <= 0 or alpha_gap <= 0:
        raise RuntimeError('Seuils de continuité invalides')

    triang = mtri.Triangulation(points[:, 0], points[:, 1])
    triangles = triang.triangles
    vertices = points[triangles]
    dx = np.ptp(vertices[:, :, 0], axis=1)
    dy = np.ptp(vertices[:, :, 1], axis=1)
    area = np.abs(
        (vertices[:, 1, 0] - vertices[:, 0, 0]) * (vertices[:, 2, 1] - vertices[:, 0, 1])
        - (vertices[:, 2, 0] - vertices[:, 0, 0]) * (vertices[:, 1, 1] - vertices[:, 0, 1])
    ) * 0.5
    mask = (dx <= m_gap) & (dy <= alpha_gap) & (area > 1e-13)
    if np.count_nonzero(mask) < 10:
        raise RuntimeError(
            f'C11 {branch}: triangulation discontinue ({mask.sum()} triangles). '
            'Ne pas générer un TEST sans vérifier la géométrie des branches.'
        )
    triang.set_mask(~mask)
    verts = vertices[mask]
    weights = area[mask]
    area_support = weights.sum()

    # Échantillonnage en AIRE et non à la densité des données C11.
    chosen = rng.choice(len(verts), size=POOL, replace=True, p=weights / area_support)
    r1 = np.sqrt(rng.random(POOL))
    r2 = rng.random(POOL)
    candidates = ((1 - r1)[:, None] * verts[chosen, 0]
                  + (r1 * (1 - r2))[:, None] * verts[chosen, 1]
                  + (r1 * r2)[:, None] * verts[chosen, 2])
    span = np.maximum(np.ptp(points, axis=0), 1e-8)
    selection = select_spaced_points(candidates, train, N, rng, span)

    # Les cellules qui devraient accueillir au moins 5 points sous un tirage
    # uniforme ne doivent pas rester vides : arrêt si trou significatif.
    bounds = [[points[:, 0].min(), points[:, 0].max()],
              [points[:, 1].min(), points[:, 1].max()]]
    cnt_pool = np.histogram2d(candidates[:, 0], candidates[:, 1], bins=(20, 20), range=bounds)[0]
    cnt_new = np.histogram2d(selection[:, 0], selection[:, 1], bins=(20, 20), range=bounds)[0]
    empty = int(np.sum((cnt_pool / POOL * N >= 5) & (cnt_new == 0)))
    if empty:
        raise RuntimeError(f'TEST {branch}: {empty} cellules significatives vides, tirage rejeté')

    info = dict(
        branch=branch, n_test=len(selection), n_train=len(train),
        n_valid_c11=len(points), n_mach_slices=len(mach_values),
        n_triangles_accepted=int(np.count_nonzero(mask)),
        n_triangles_rejected=int(np.count_nonzero(~mask)),
        alpha_gap_max=alpha_gap, mach_gap_max=m_gap,
        approximate_support_area=float(area_support),
        significant_empty_cells=empty,
        sha256_reference_c11=sha256(path),
        sha256_train_anchors=sha256(anch),
        source_c11=str(path.relative_to(ROOT)),
        source_train=str(anch.relative_to(ROOT)),
        status='GEOMETRIE_PROPOSEE_NON_CERTIFIEE_CLASSIQUEMENT',
    )
    print(f"{branch} : {N} TEST | {len(points)} points C11 instables | "
          f"{len(mach_values)} Mach distincts | {mask.sum()} triangles admis | "
          f"{empty} cellule significative vide")
    return selection, points, train, triang, info


def main():
    outputs = [OUT / 'TEST_A_2000_UNIFORM_V1.csv',
               OUT / 'TEST_B_2000_UNIFORM_V1.csv',
               OUT / 'MANIFEST_UNIFORM_V1.json',
               FIGDIR / 'F02_support_et_TEST_uniforme_proposition.pdf',
               FIGDIR / 'F02_support_et_TEST_uniforme_proposition.png']
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise SystemExit('STOP: sorties existent déjà; aucune écriture:\n' + '\n'.join(existing))
    rng = np.random.default_rng(SEED)
    result = {b: build_branch(b, rng) for b in ('A', 'B')}

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), constrained_layout=True)
    for ax, b, color in zip(axes, ('A', 'B'), ('#008a90', '#d97b26')):
        samples, points, train, triang, info = result[b]
        ax.tripcolor(triang, facecolors=np.ones(len(triang.triangles)),
                     cmap='Greys', vmin=0, vmax=4, alpha=.18, zorder=1)
        ax.scatter(points[:, 0], points[:, 1], s=5, color='#848e98', alpha=.3,
                   label='C11 instable (points sources)', rasterized=True, zorder=2)
        ax.scatter(samples[:, 0], samples[:, 1], s=8, color=color, alpha=.65,
                   label=f'Nouveau TEST (n={N})', rasterized=True, zorder=3)
        ax.scatter(train[:, 0], train[:, 1], marker='*', s=105,
                   color='#f0b04c', edgecolor='#242424', linewidth=.5,
                   label=f'TRAIN (n={len(train)})', zorder=4)
        ax.set(xlabel='Mach M', ylabel=r'$\alpha$', title=f'Branche {b} — support C11 interpolé localement')
        ax.grid(alpha=.15)
        ax.legend(loc='best', fontsize=9)
    fig.suptitle('Proposition de TEST uniforme en aire — 2 000 points par branche\n'
                 'Géométrie dérivée de C11 : À VALIDER AVANT LE SOLVEUR CLASSIQUE',
                 fontsize=14, fontweight='bold')

    # Écriture seulement une fois les DEUX branches contrôlées.
    OUT.mkdir(parents=True, exist_ok=True)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for b in ('A', 'B'):
        data = result[b][0]
        path = OUT / f'TEST_{b}_2000_UNIFORM_V1.csv'
        with path.open('x', newline='') as fh:
            writer = csv.writer(fh)
            writer.writerow(('sample_id', 'branch', 'Mach', 'alpha', 'reference_status'))
            for i, (m, a) in enumerate(data):
                writer.writerow((i if b == 'A' else 2000 + i, b,
                                 f'{m:.12f}', f'{a:.12f}', 'PENDING_CLASSICAL'))
    manifest = dict(seed=SEED, n_per_branch=N, pool_per_branch=POOL,
                    method='Delaunay C11 local continuity + uniform area sampling + median-bisected strata',
                    alpha_gap_factor=ALPHA_GAP_FACTOR, mach_gap_factor=MACH_GAP_FACTOR,
                    branches={b: result[b][4] for b in ('A', 'B')},
                    warning='Les coordonnées sont candidates, NON des références classiques certifiées.')
    (OUT / 'MANIFEST_UNIFORM_V1.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    fig.savefig(FIGDIR / 'F02_support_et_TEST_uniforme_proposition.pdf', bbox_inches='tight')
    fig.savefig(FIGDIR / 'F02_support_et_TEST_uniforme_proposition.png', dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('PROPOSITION CRÉÉE (aucun solveur ni inférence exécuté) :', OUT)
    print('FIGURE :', FIGDIR / 'F02_support_et_TEST_uniforme_proposition.pdf')


if __name__ == '__main__':
    main()
