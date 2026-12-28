from pathlib import Path
from collections import defaultdict
import csv
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path.home() / 'Documents' / 'Part_III_article'
SRC = ROOT / 'sources_brutes'
OUT = ROOT / 'article' / '06_assets' / 'figures' / 'bloc_A'

C11 = SRC / 'classical_ref' / 'spectral' / 'C11'
V19 = SRC / 'results' / 'analysis' / 'C31_V19_FINAL_TEST_AB_2000_V1'
ANCHORS = SRC / 'assets' / 'anchors'

FILES = {
    'A': {
        'reference': C11 / 'reference_jet_branchA_full.csv',
        'test': V19 / 'TEST_A_2000.csv',
        'train': ANCHORS / 'C30j42' / 'C30J42_ANCHORS_A_N042_V1.csv',
        'n_train': 42,
    },
    'B': {
        'reference': C11 / 'reference_jet_branchB_full.csv',
        'test': V19 / 'TEST_B_2000.csv',
        'train': next((p for p in (
            ANCHORS / 'C26_B34_wcr08_v1' / 'C12D_ANCHORS_B_N034.csv',
            ANCHORS / 'C12d' / 'C12D_ANCHORS_B_N034.csv',
        ) if p.is_file()), ANCHORS / 'C26_B34_wcr08_v1' / 'C12D_ANCHORS_B_N034.csv'),
        'n_train': 34,
    },
}

# Alias des colonnes : ne jamais substituer c_r / c_i par des valeurs inventées.
ALIASES = {
    'Mach': ('Mach', 'M', 'mach_number', 'machnumber'),
    'alpha': ('alpha', 'wavenumber', 'wave_number', 'k'),
    'cr': ('cr_final', 'cr_ref', 'cr', 'c_r', 'c_real', 'creal', 'real_c', 'phase_speed_real'),
    'ci': ('ci_final', 'ci_ref', 'ci', 'c_i', 'c_imag', 'c_imaginary', 'cimag', 'imag_c'),
}


def normalized(s):
    return re.sub(r'[^a-z0-9]', '', str(s).lower())


def load_csv(path, spectral=True):
    if not path.is_file():
        raise FileNotFoundError(f'Fichier absent : {path}')
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        raw = list(reader)
    if not raw:
        raise ValueError(f'CSV vide : {path}')
    actual = {normalized(c): c for c in fieldnames}
    found = {}
    for name, options in ALIASES.items():
        for opt in options:
            if normalized(opt) in actual:
                found[name] = actual[normalized(opt)]
                break
    for needed in ('Mach', 'alpha'):
        if needed not in found:
            raise ValueError(f'{path.name} : colonne {needed} manquante; colonnes : {fieldnames}')
    if spectral and not all(x in found for x in ('cr', 'ci')):
        raise ValueError(
            f'{path.name} : colonnes c_r / c_i non reconnues. '
            f'Colonnes réelles : {fieldnames}\n'
            'Afficher cet en-tête pour adapter le lecteur; ne pas tracer de fausses valeurs propres.'
        )
    required = ['Mach', 'alpha'] + (['cr', 'ci'] if spectral else [])
    values = defaultdict(list)
    rejected = 0
    for r in raw:
        try:
            vals = {name: float(r[found[name]]) for name in required}
            if not all(np.isfinite(v) for v in vals.values()):
                raise ValueError('non-finite')
        except (ValueError, TypeError, KeyError):
            rejected += 1
            continue
        for name, value in vals.items():
            values[name].append(value)
    if not values['Mach']:
        raise ValueError(f'Aucune ligne numérique valide : {path}')
    result = {key: np.asarray(v, dtype=float) for key, v in values.items()}
    result['has_spectrum'] = spectral
    result['rejected'] = rejected
    return result


def read_train(path):
    # Les ancres peuvent ne contenir que (M, alpha).
    with path.open(newline='', encoding='utf-8-sig') as f:
        names = list(csv.DictReader(f).fieldnames or [])
    detected = {normalized(x) for x in names}
    has_spectrum = all(
        any(normalized(alias) in detected for alias in ALIASES[name])
        for name in ('cr', 'ci')
    )
    return load_csv(path, spectral=has_spectrum)


def exact_mach_slices(reference, max_slices=6):
    # Une ligne est tracée UNIQUEMENT pour M constant, sans reconstituer
    # artificiellement des trajectoires entre des Mach différents.
    M, alpha = reference['Mach'], reference['alpha']
    keys = np.round(M, 8)
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[float(key)].append(i)
    eligible = [
        (key, np.asarray(ids, dtype=int))
        for key, ids in groups.items()
        if len(ids) >= 6 and len(np.unique(np.round(alpha[ids], 8))) >= 6
    ]
    eligible.sort(key=lambda t: t[0])
    if not eligible:
        return []
    indices = sorted(set(np.linspace(0, len(eligible) - 1, min(max_slices, len(eligible))).round().astype(int)))
    result = []
    for j in indices:
        key, ids = eligible[j]
        ids = ids[np.argsort(alpha[ids])]
        result.append((key, ids))
    return result


plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
})

fig, axes = plt.subplots(3, 2, figsize=(15, 15), constrained_layout=True)
fig.suptitle('F02 | Branches spectrales et couverture TRAIN / TEST', fontsize=18, fontweight='bold')

for col, branch in enumerate(('A', 'B')):
    paths = FILES[branch]
    ref = load_csv(paths['reference'])
    test = load_csv(paths['test'])
    train = read_train(paths['train'])
    if len(test['Mach']) != 2000 or len(train['Mach']) != paths['n_train']:
        raise ValueError(f'Branche {branch}: effectifs TEST/TRAIN inattendus')

    slices = exact_mach_slices(ref)
    cr_ax, ci_ax, domain_ax = axes[0, col], axes[1, col], axes[2, col]

    for ax, value in ((cr_ax, 'cr'), (ci_ax, 'ci')):
        # Tous les points TEST sont vrais, mais n'appartiennent pas à un même Mach.
        ax.scatter(test['alpha'], test[value], s=7, c='#2688af', alpha=.16,
                   edgecolors='none', rasterized=True, zorder=1)
        if train['has_spectrum']:
            ax.scatter(train['alpha'], train[value], s=38, marker='*',
                       c='#ed8c2c', edgecolors='#3a2e21', linewidths=.4,
                       zorder=5)
        if slices:
            colors = plt.cm.viridis(np.linspace(.08, .84, len(slices)))
            for (m, ids), color in zip(slices, colors):
                ax.plot(ref['alpha'][ids], ref[value][ids], lw=2,
                        color=color, label=f'M = {m:.3g}', zorder=3)
                ax.scatter(ref['alpha'][ids], ref[value][ids], s=8,
                           color=color, alpha=.65, zorder=4)
        else:
            # Pas de fausses lignes si C11 ne contient pas de coupes M constantes.
            ax.scatter(ref['alpha'], ref[value], s=15, c='#303b48',
                       alpha=.6, label='C11 (valeurs classiques)', zorder=3)
        ax.set_xlabel(r'Nombre d\'onde $\alpha$')
        ax.set_ylabel(r'$c_r$' if value == 'cr' else r'$c_i$')
        ax.grid(alpha=.18)
    cr_ax.set_title(f'Branche {branch} — partie réelle $c_r$')
    ci_ax.set_title(f'Branche {branch} — partie imaginaire $c_i$')
    if slices:
        cr_ax.legend(loc='best', fontsize=8, ncol=2, title='Coupes C11 à M constant')
    else:
        cr_ax.text(.02, .98, 'C11 : aucune coupe à Mach exactement constant;\n'
                   'points non reliés pour éviter une fausse branche',
                   transform=cr_ax.transAxes, ha='left', va='top', fontsize=9,
                   bbox=dict(facecolor='white', edgecolor='#ddd', alpha=.9))

    domain_ax.scatter(ref['Mach'], ref['alpha'], s=10, c='#8b929a', alpha=.2,
                      edgecolors='none', rasterized=True, zorder=1)
    domain_ax.scatter(test['Mach'], test['alpha'], s=10, c='#2688af', alpha=.55,
                      edgecolors='none', rasterized=True, zorder=2)
    domain_ax.scatter(train['Mach'], train['alpha'], s=80, marker='*',
                      c='#ed8c2c', edgecolors='#282828', linewidths=.6, zorder=5)
    domain_ax.set_title(f'Branche {branch} — positions des échantillons')
    domain_ax.set_xlabel('Nombre de Mach $M$')
    domain_ax.set_ylabel(r'Nombre d\'onde $\alpha$')
    domain_ax.grid(alpha=.18)
    print(f'Branche {branch}: C11={len(ref["Mach"])} points spectraux; '
          f'TEST={len(test["Mach"])}; TRAIN={len(train["Mach"])}; '
          f'coupes C11 à M fixe={len(slices)}; '
          f'c_r/c_i des TRAIN présents={train["has_spectrum"]}')
    if ref['rejected'] or test['rejected'] or train['rejected']:
        print(f'  Lignes non numériques ignorées: C11={ref["rejected"]}, '
              f'TEST={test["rejected"]}, TRAIN={train["rejected"]}')

fig.legend(handles=[
    Line2D([0],[0], marker='o', linestyle='None', color='#8b929a', markersize=7,
           label='Références spectrales classiques C11 (position en bas)'),
    Line2D([0],[0], marker='o', linestyle='None', color='#2688af', markersize=7,
           label='TEST V19 (c_r et c_i classiques, tous Mach)'),
    Line2D([0],[0], marker='*', linestyle='None', markerfacecolor='#ed8c2c',
           markeredgecolor='#282828', markersize=10,
           label='Ancres TRAIN A42/B34 (spectre si disponible dans le CSV)'),
], loc='outside lower center', ncol=3, frameon=False, fontsize=9)

OUT.mkdir(parents=True, exist_ok=True)
for ext in ('pdf', 'png', 'svg'):
    path = OUT / f'F02_branches_spectrales_train_test.{ext}'
    fig.savefig(path, bbox_inches='tight', dpi=300 if ext == 'png' else None)
    print('Créé:', path)
plt.close(fig)
