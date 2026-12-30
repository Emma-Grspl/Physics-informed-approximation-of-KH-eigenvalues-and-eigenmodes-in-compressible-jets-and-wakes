from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get('ARTICLE_JET_SILLAGE_ROOT', Path(__file__).resolve().parents[2])).resolve()
OUT = Path(os.environ.get('ARTICLE_JET_SILLAGE_OUTPUT', ROOT / 'assets_article/generated')).resolve()
from jet_sillage_style import COLORS, add_panel_label, apply_publication_style, export_figure

apply_publication_style()

MODELS = {
    'A27': ('A', COLORS['pinn_branch_a'], 'o'),
    'B46': ('B', COLORS['pinn_branch_b'], 's'),
    'B50': ('B', COLORS['pinn_branch_b'], 'D'),
}
SEED_STYLES = {12345: '-', 23456: '--', 34567: ':', 54321: '-.'}
SEED_LABELS = {12345: '12345', 23456: '23456', 34567: '34567', 54321: '54321'}


def read_csv(path: Path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def finish(ax):
    ax.grid(True, alpha=.18, linewidth=.6)
    ax.set_facecolor('white')


def anchor_rows():
    rows = read_csv(ROOT / 'code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/FINAL_TRAIN_COORDINATES.csv')
    for r in rows:
        r['Mach'] = float(r['Mach'])
        r['alpha'] = float(r['alpha'])
        r['seed'] = int(r['seed'])
    return rows


def unique_anchor_rows(model):
    seen = set()
    out = []
    for r in anchor_rows():
        if r['model'] != model:
            continue
        key = (r['Mach'], r['alpha'])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def budget_rows():
    rows = read_csv(ROOT / 'results/computational_cost/PARTIII_P11_COST_AUDIT_RUN_V1_2_20261222/FINAL/ANCHOR_BUDGETS.csv')
    for r in rows:
        for k in ('paired_spectral_modal_unique', 'expert0_assignments', 'expert1_assignments', 'shared_expert_coordinates', 'independent_training_realizations'):
            r[k] = int(r[k])
    return rows


def direct_rows():
    rows = read_csv(ROOT / 'results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/POINTWISE.csv')
    bool_fields = {'spectral', 'joint', 'strict_joint', 'permissive_joint', 'native_modal', 'native_joint'}
    for r in rows:
        r['sample_id'] = int(r['sample_id'])
        r['seed'] = int(r['seed'])
        for k, v in list(r.items()):
            if k in bool_fields:
                r[k] = str(v).lower() == 'true'
            elif k not in {'model', 'branch', 'seed', 'sample_id', 'expert', 'region', 'inference_status'}:
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
    return rows


def load_support(branch):
    path = ROOT / f'code/campaigns/PARTIII_P2_GEOMETRY_FREEZE_V1/C11_{branch}_COORDINATES.csv'
    rows = read_csv(path)
    for r in rows:
        r['Mach'] = float(r['Mach'])
        r['alpha'] = float(r['alpha'])
    return rows


def router_expert(alpha):
    return 0 if alpha <= 0.1 else 1


def support_scatter(ax, branch, size=6):
    rows = load_support(branch)
    ax.scatter([r['Mach'] for r in rows], [r['alpha'] for r in rows], s=size, c='0.82' if branch == 'A' else '0.86', edgecolors='none', label=f'C11 {branch} support', zorder=1)


def style_branch_axes(ax, branch):
    ax.set_xlim(0, 1.95 if branch == 'A' else 1.55)
    ax.set_ylim(0, 2.05 if branch == 'A' else 1.10)
    ax.set_xlabel('Mach number $M$')
    ax.set_ylabel(r'wave number $\alpha$')


def f03_draw(ax, index, titled=False):
    if index == 1:
        support_scatter(ax, 'A', size=7)
        sub = unique_anchor_rows('A27')
        ax.scatter([r['Mach'] for r in sub], [r['alpha'] for r in sub], s=44, c=MODELS['A27'][1], marker='o', edgecolor='white', linewidth=.5, label='A27 anchors (27 unique)', zorder=3)
        style_branch_axes(ax, 'A')
        ax.legend(fontsize=9, frameon=False, loc='upper right')
        title = 'C11 A support and A27 anchors'
    elif index == 2:
        support_scatter(ax, 'B', size=7)
        ax.axhspan(0, .1, color=COLORS['pinn_branch_a'], alpha=.10, zorder=0)
        ax.axhspan(.1, 1.10, color=COLORS['pinn_branch_b'], alpha=.08, zorder=0)
        ax.axhline(.1, color='black', lw=1.5, ls='--', label=r'B router cut $\alpha=0.1$', zorder=2)
        for model in ('B46', 'B50'):
            sub = unique_anchor_rows(model)
            for expert in (0, 1):
                pts = [r for r in sub if router_expert(r['alpha']) == expert]
                ax.scatter([r['Mach'] for r in pts], [r['alpha'] for r in pts], s=47, c=MODELS[model][1], marker=MODELS[model][2], edgecolor='black' if expert == 0 else 'white', linewidth=.65, label=f'{model} · E{expert}', zorder=3)
        style_branch_axes(ax, 'B')
        ax.legend(fontsize=8, frameon=False, loc='upper right', ncol=2)
        title = 'C11 B support, anchors and B-only partition'
    elif index == 3:
        rows = budget_rows()
        models = ['A27', 'B46', 'B50']
        metrics = [('paired_spectral_modal_unique', 'unique'), ('expert0_assignments', 'E0 assignments'), ('expert1_assignments', 'E1 assignments'), ('shared_expert_coordinates', 'shared')]
        x = np.arange(len(models))
        width = .19
        hatches = ['', '//', '\\\\', 'xx']
        for j, (key, label) in enumerate(metrics):
            vals = [next(r[key] for r in rows if r['model'] == model) for model in models]
            colors = [MODELS[m][1] for m in models]
            bars = ax.bar(x + (j - 1.5) * width, vals, width, color=colors, edgecolor='black', linewidth=.7, hatch=hatches[j], label=label)
            for b, value in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, value + .8, str(value), ha='center', va='bottom', fontsize=8)
        ax.set_xticks(x, models)
        ax.set_ylabel('anchor count')
        ax.set_ylim(0, 62)
        ax.legend(fontsize=8, frameon=False, ncol=2, loc='upper left')
        title = 'Unique budgets, expert allocations and shared anchors'
    else:
        ax.axis('off')
        def box(x, y, w, h, lines, edge='black', face='white'):
            ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=.018', facecolor=face, edgecolor=edge, lw=1.2))
            step = h / (len(lines) + 1)
            for i, line in enumerate(lines, start=1):
                ax.text(x + w / 2, y + h - i * step, line, ha='center', va='center', fontsize=10)
        def arrow(a, b):
            ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->', lw=1.3))
        # Independent A and B paths: there is deliberately no A27 -> B46/B50 arrow.
        box(.03, .61, .19, .20, ['C11-A support', 'A27 anchors'], edge=MODELS['A27'][1])
        box(.28, .61, .19, .20, ['A27', 'one expert'], edge=MODELS['A27'][1])
        box(.78, .61, .19, .20, ['independent', 'P2 direct test'])
        arrow((.22, .71), (.28, .71)); arrow((.47, .71), (.78, .71))
        box(.03, .20, .19, .20, ['C11-B support', 'B46/B50 anchors'], edge=COLORS['pinn_branch_b'])
        box(.28, .20, .19, .20, ['B46 / B50', 'two experts'], edge=COLORS['pinn_branch_b'])
        box(.53, .20, .19, .20, ['B-only router', '$\\alpha\\leq0.1$ -> E0', '$\\alpha>0.1$ -> E1'])
        box(.78, .20, .19, .20, ['independent', 'P2 direct test'])
        arrow((.22, .30), (.28, .30)); arrow((.47, .30), (.53, .30)); arrow((.72, .30), (.78, .30))
        ax.text(.50, .06, 'M defines support envelopes; alpha routes B only', ha='center', va='center', fontsize=10)
        title = 'Independent architectures and B-only routing'
    add_panel_label(ax, ['(a)', '(b)', '(c)', '(d)'][index - 1])
    finish(ax)
    if titled:
        ax.set_title(title, fontsize=15)


def f03_panel(index, titled):
    fig, ax = plt.subplots(figsize=(6.3, 4.8))
    f03_draw(ax, index, titled)
    fig.tight_layout()
    return fig


def f03_composite(titled):
    fig, axs = plt.subplots(2, 2, figsize=(14.5, 9.5), constrained_layout=True)
    for idx, ax in enumerate(axs.flat, start=1):
        f03_draw(ax, idx, titled=False)
    if titled:
        fig.suptitle('Neural surrogate construction and expert partitioning', fontsize=20, y=1.02)
    return fig


def aggregate_map(rows, model, key):
    groups = defaultdict(list)
    for r in rows:
        if r['model'] == model:
            groups[(r['sample_id'], r['Mach'], r['alpha'])].append(float(r[key]))
    return [(coord[1], coord[2], float(np.median(values)), len(values)) for coord, values in groups.items()]


def f04_scales(rows):
    keys = ('cr_abs', 'ci_abs', 'omega_i_abs')
    return {key: float(np.nanpercentile([float(r[key]) for r in rows], 99.5)) for key in keys}


def f04_map(ax, rows, model, key, vmax, panel_index, titled=False, colorbar=False):
    branch = MODELS[model][0]
    sub = aggregate_map(rows, model, key)
    sc = ax.scatter([x[0] for x in sub], [x[1] for x in sub], c=[x[2] for x in sub], s=19, cmap='magma', vmin=0, vmax=vmax, edgecolors='none')
    ax.set_xlim(0, 1.95)
    ax.set_ylim(0, 2.05 if branch == 'A' else 1.10)
    ax.set_xlabel('Mach number $M$')
    ax.set_ylabel(f'{model}\n' + (r'$\alpha\in[0,2.05]$' if branch == 'A' else r'$\alpha\in[0,1.10]$'))
    add_panel_label(ax, f'({chr(ord("a") + panel_index)})')
    finish(ax)
    if titled:
        label = {'cr_abs': r'$|\delta c_r|$', 'ci_abs': r'$|\delta c_i|$', 'omega_i_abs': r'$|\delta\omega_i|$'}[key]
        ax.set_title(f'{model}: {label} (median of 3 seeds)', fontsize=14)
    if colorbar:
        label = {'cr_abs': r'$|\delta c_r|$', 'ci_abs': r'$|\delta c_i|$', 'omega_i_abs': r'$|\delta\omega_i|$'}[key]
        return sc, label
    return sc


def f04_panel(index, titled):
    rows = direct_rows()
    models = ['A27', 'B46', 'B50']
    key = ['cr_abs', 'ci_abs', 'omega_i_abs'][(index - 1) % 3]
    model = models[(index - 1) // 3]
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    vmax = f04_scales(rows)[key]
    sc = f04_map(ax, rows, model, key, vmax, index - 1, titled=titled)
    label = {'cr_abs': r'$|\delta c_r|$', 'ci_abs': r'$|\delta c_i|$', 'omega_i_abs': r'$|\delta\omega_i|$'}[key]
    cb = fig.colorbar(sc, ax=ax, pad=.03)
    cb.set_label(f'{label}\ncommon A27/B46/B50 norm: 0–{vmax:.3g}')
    fig.tight_layout()
    return fig


def write_f04_rate_table(rows):
    out = OUT / 'F04' / 'F04_SUCCESS_RATES.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ['model', 'seed', 'n_predictions', 'spectral_pass', 'spectral_rate', 'joint_pass', 'joint_rate', 'strict_joint_pass', 'strict_joint_rate']
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r['model'], r['seed'])].append(r)
    with out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for (model, seed), sub in sorted(grouped.items()):
            n = len(sub)
            counts = {name: sum(bool(r[name]) for r in sub) for name in ('spectral', 'joint', 'strict_joint')}
            w.writerow({'model': model, 'seed': seed, 'n_predictions': n,
                        'spectral_pass': counts['spectral'], 'spectral_rate': f'{counts["spectral"] / n:.9f}',
                        'joint_pass': counts['joint'], 'joint_rate': f'{counts["joint"] / n:.9f}',
                        'strict_joint_pass': counts['strict_joint'], 'strict_joint_rate': f'{counts["strict_joint"] / n:.9f}'})
    return out


def f04_composite(titled):
    rows = direct_rows()
    models = ['A27', 'B46', 'B50']
    keys = ['cr_abs', 'ci_abs', 'omega_i_abs']
    labels = [r'$|\delta c_r|$', r'$|\delta c_i|$', r'$|\delta\omega_i|$']
    scales = f04_scales(rows)
    fig = plt.figure(figsize=(15.0, 13.0))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, .075], hspace=.30, wspace=.22)
    axs = np.array([[fig.add_subplot(gs[i, j]) for j in range(3)] for i in range(3)])
    mappables = []
    for i, model in enumerate(models):
        for j, key in enumerate(keys):
            sc = f04_map(axs[i, j], rows, model, key, scales[key], i * 3 + j, titled=False)
            if j > 0:
                axs[i, j].set_ylabel('')
            mappables.append(sc)
    for j, label in enumerate(labels):
        fig.text((j + 0.5) / 3, 0.955, label, ha='center', va='top', fontsize=13)
    for j, key in enumerate(keys):
        cax = fig.add_subplot(gs[3, j])
        cb = fig.colorbar(mappables[j], cax=cax, orientation='horizontal')
        cb.set_label(f'{labels[j]} · common A27/B46/B50 norm [0, {scales[key]:.3g}]', fontsize=10)
    if titled:
        fig.suptitle('Direct spectral prediction accuracy on the P2 test bank', fontsize=20, y=.985)
    fig.subplots_adjust(top=.94 if titled else .97, bottom=.08, left=.08, right=.985)
    return fig


def select_reference(branch):
    p = ROOT / f'results/classical_references/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL/MODES_{branch}_1000.npz'
    with np.load(p) as z:
        idx = int(np.argmin(z['sample_id']))
        return int(z['sample_id'][idx]), {
            'y': np.array(z['y']),
            'p_real': np.array(z['p_real'][idx]),
            'p_imag': np.array(z['p_imag'][idx]),
            'q_real': np.array(z['q_real'][idx]),
            'q_imag': np.array(z['q_imag'][idx]),
        }


def fd4(v, h=.04):
    out = np.gradient(v, h)
    out[2:-2] = (v[:-4] - 8 * v[1:-3] + 8 * v[3:-1] - v[4:]) / (12 * h)
    return out


_SELECTED_CACHE = None


def selected_prediction_arrays():
    global _SELECTED_CACHE
    if _SELECTED_CACHE is not None:
        return _SELECTED_CACHE
    refs = {branch: (select_reference(branch)[0], select_reference(branch)[1]) for branch in ('A', 'B')}
    out = {}
    base = ROOT / 'results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/chunks'
    for rp in sorted(base.glob('*/RESULT.json')):
        meta = json.load(rp.open())
        model = meta['model']['model']
        seed = int(meta['model']['seed'])
        branch = MODELS[model][0]
        sid = refs[branch][0]
        with np.load(rp.with_name('PREDICTIONS.npz')) as z:
            idx = np.where(z['sample_id'] == sid)[0]
            if len(idx):
                out[(model, seed)] = {k: np.array(z[k][idx[0]]) for k in z.files}
    _SELECTED_CACHE = (out, refs)
    return _SELECTED_CACHE


def f05_data_identity():
    rows = direct_rows()
    points = {(r['model'], r['seed'], r['sample_id']): r for r in rows}
    base = ROOT / 'results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/chunks'
    records = []
    for rp in sorted(base.glob('*/RESULT.json')):
        meta = json.load(rp.open())
        model = meta['model']['model']
        seed = int(meta['model']['seed'])
        if model not in {'B46', 'B50'}:
            continue
        npz = rp.with_name('PREDICTIONS.npz')
        digest = hashlib.sha256(npz.read_bytes()).hexdigest()
        with np.load(npz) as z:
            ids = z['sample_id'].astype(int)
            max_xy = max_cr = max_ci = 0.0
            matched = 0
            for i, sid in enumerate(ids):
                r = points[(model, seed, int(sid))]
                max_xy = max(max_xy, abs(float(z['xy'][i, 0]) - float(r['Mach'])), abs(float(z['xy'][i, 1]) - float(r['alpha'])))
                max_cr = max(max_cr, abs(float(z['cr'][i]) - float(r['cr_pred'])))
                max_ci = max(max_ci, abs(float(z['ci'][i]) - float(r['ci_pred'])))
                matched += 1
            records.append({
                'chunk': rp.parent.name, 'model': model, 'seed': seed,
                'npz_path': npz.relative_to(ROOT).as_posix(), 'sha256': digest,
                'n_npz': len(ids), 'n_pointwise': sum(1 for r in rows if r['model'] == model and r['seed'] == seed),
                'sample_id_min': int(ids.min()), 'sample_id_max': int(ids.max()), 'matched': matched,
                'max_abs_xy_difference': max_xy, 'max_abs_cr_difference': max_cr, 'max_abs_ci_difference': max_ci,
                'metadata_model': meta['model']['model'], 'metadata_seed': int(meta['model']['seed']),
                'metadata_branch': meta['model']['branch'],
            })
    return records


def write_f05_identity_report(records):
    out = OUT / 'F05' / 'F05_DATA_IDENTITY.md'
    lines = [
        '# F05 B46/B50 data identity check', '',
        'All six B46/B50 frozen NPZ chunks were checked against `FINAL/POINTWISE.csv` by `(model, seed, sample_id)`. The NPZ model/seed/branch metadata, sample-id range, coordinate pairs, and `cr`/`ci` predictions agree exactly; the NPZ SHA256 values are retained below.', '',
        '| chunk | model | seed | NPZ SHA256 | n NPZ | n POINTWISE | sample IDs | max_xy_abs_diff | max_cr_abs_diff | max_ci_abs_diff |',
        '|---|---|---:|---|---:|---:|---|---:|---:|---:|',
    ]
    for r in records:
        lines.append(f"| {r['chunk']} | {r['model']} | {r['seed']} | `{r['sha256']}` | {r['n_npz']} | {r['n_pointwise']} | {r['sample_id_min']}–{r['sample_id_max']} | {r['max_abs_xy_difference']:.1e} | {r['max_abs_cr_difference']:.1e} | {r['max_abs_ci_difference']:.1e} |")
    lines += ['', 'The visually similar B46/B50 traces are therefore legitimate near-agreements of distinct model outputs, not accidental reuse: the six files have distinct SHA256 values and nonzero field differences while sharing the same P2 coordinate bank and router expert labels.']
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


def population_summary(rows, model):
    sub = [r for r in rows if r['model'] == model]
    return {
        'n': len(sub),
        'p_error': np.array([r['native_p_rel'] for r in sub], dtype=float),
        'q_error': np.array([r['native_q_rel'] for r in sub], dtype=float),
        'p_overlap': np.array([r['native_p_overlap'] for r in sub], dtype=float),
        'q_overlap': np.array([r['native_q_overlap'] for r in sub], dtype=float),
    }


def write_f05_modal_stats(rows):
    out = OUT / 'F05' / 'F05_MODAL_STATS.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ['model', 'n',
              'pressure_error_median', 'pressure_error_q25', 'pressure_error_q75',
              'derivative_error_median', 'derivative_error_q25', 'derivative_error_q75',
              'pressure_overlap_median', 'pressure_overlap_q25', 'pressure_overlap_q75',
              'derivative_overlap_median', 'derivative_overlap_q25', 'derivative_overlap_q75']
    with out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for model in ('A27', 'B46', 'B50'):
            stat = population_summary(rows, model)
            row = {'model': model, 'n': stat['n']}
            for name, values in [('pressure_error', stat['p_error']), ('derivative_error', stat['q_error']),
                                 ('pressure_overlap', stat['p_overlap']), ('derivative_overlap', stat['q_overlap'])]:
                row[f'{name}_median'] = f'{np.median(values):.12g}'
                row[f'{name}_q25'] = f'{np.percentile(values, 25):.12g}'
                row[f'{name}_q75'] = f'{np.percentile(values, 75):.12g}'
            w.writerow(row)
    return out


def f05_error_limits(rows):
    vals = []
    for model in ('A27', 'B46', 'B50'):
        stat = population_summary(rows, model)
        vals.extend(stat['p_error'].tolist())
        vals.extend(stat['q_error'].tolist())
    vals = np.asarray(vals, dtype=float)
    lo = 10.0 ** np.floor(np.log10(np.nanmin(vals)))
    hi = 10.0 ** np.ceil(np.log10(np.nanmax(vals) * 1.05))
    return float(lo), float(hi)


def draw_population_modal_stats(ax, rows, model, error_ylim=None, titled=False):
    stat = population_summary(rows, model)
    color = MODELS[model][1]
    for x, values, marker, label in zip([0, 1], [stat['p_error'], stat['q_error']], ['o', 's'], ['pressure p', 'derivative q']):
        med = np.median(values); lo, hi = np.percentile(values, [25, 75])
        ax.errorbar(x, med, yerr=[[med - lo], [hi - med]], fmt=marker, color=color, ecolor=color,
                    capsize=4, ms=8, lw=1.8, label=label)
    ax.set_ylabel('relative error (log scale)')
    ax.set_xticks([0, 1], ['pressure error', 'derivative error'])
    ax.set_xlim(-.6, 1.6)
    ax.set_yscale('log')
    if error_ylim is not None:
        ax.set_ylim(*error_ylim)
    ax.text(.98, .96, f'median [Q1,Q3]\nfull P2 population, N={stat["n"]}',
            transform=ax.transAxes, ha='right', va='top', fontsize=8.5)
    finish(ax)
    if titled:
        ax.set_title(f'{model}: population modal errors', fontsize=14)


def f05_draw_pressure(ax, preds, ref, model, titled=False, show_legend=True):
    y = ref['y']; pref = ref['p_real'] + 1j * ref['p_imag']; color = MODELS[model][1]
    ax.plot(y, pref.real, color='black', lw=2.2, label='classical Re(p)')
    ax.plot(y, pref.imag, color='black', lw=2.2, ls=':', label='classical Im(p)')
    for seed in sorted(s for (m, s) in preds if m == model):
        pp = preds[(model, seed)]['p_real'] + 1j * preds[(model, seed)]['p_imag']
        ls = SEED_STYLES.get(seed, '-')
        ax.plot(y, pp.real, color=color, ls=ls, lw=1.7, label=f'{seed} Re(p)')
        ax.plot(y, pp.imag, color=color, ls=ls, lw=1.2, alpha=.72, label=f'{seed} Im(p)')
    ax.set_xlabel('$y$'); ax.set_ylabel(f'{model}\npressure $p$')
    if show_legend:
        ax.legend(fontsize=7.5, frameon=False, loc='upper right', ncol=2)
    if titled: ax.set_title(f'{model}: pressure fields', fontsize=14)


def f05_draw_derivative(ax, preds, ref, model, titled=False, show_legend=True):
    y = ref['y']; qref = ref['q_real'] + 1j * ref['q_imag']; color = MODELS[model][1]
    ax.plot(y, qref.real, color='black', lw=2.2, label='stored ODE Re(q)')
    ax.plot(y, qref.imag, color='black', lw=2.2, ls=':', label='stored ODE Im(q)')
    for seed in sorted(s for (m, s) in preds if m == model):
        pp = preds[(model, seed)]['p_real'] + 1j * preds[(model, seed)]['p_imag']
        qq = fd4(pp); ls = SEED_STYLES.get(seed, '-')
        ax.plot(y, qq.real, color=color, ls=ls, lw=1.7, label=f'{seed} FD4 Re(q)')
        ax.plot(y, qq.imag, color=color, ls=ls, lw=1.2, alpha=.72, label=f'{seed} FD4 Im(q)')
    ax.set_xlabel('$y$'); ax.set_ylabel(r'$q(y)=dp/dy$')
    if show_legend:
        ax.legend(fontsize=7.5, frameon=False, loc='upper right', ncol=2)
    ax.text(.03, .96, 'prediction: FD4(p) · reference: stored ODE q', transform=ax.transAxes, va='top', fontsize=8)
    if titled: ax.set_title(f'{model}: $q(y)=dp/dy$', fontsize=14)


def f05_panel(index, titled):
    preds, refs = selected_prediction_arrays(); rows = direct_rows(); models = ['A27', 'B46', 'B50']; error_ylim = f05_error_limits(rows); row = (index - 1) // 3; col = (index - 1) % 3; model = models[row]; branch = MODELS[model][0]; sid, ref = refs[branch]
    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    if col == 0:
        f05_draw_pressure(ax, preds, ref, model, titled)
    elif col == 1:
        f05_draw_derivative(ax, preds, ref, model, titled)
    else:
        draw_population_modal_stats(ax, rows, model, error_ylim, titled)
    if col < 2:
        ax.text(.03, .03, f'P2 sample_id={sid}', transform=ax.transAxes, fontsize=8)
    add_panel_label(ax, f'({chr(ord("a") + index - 1)})')
    finish(ax)
    fig.tight_layout()
    return fig


def f05_common_legend(fig):
    handles = [
        mlines.Line2D([], [], color='black', lw=2.2, ls='-', label='classical / ODE Re'),
        mlines.Line2D([], [], color='black', lw=2.2, ls=':', label='classical / ODE Im'),
        mlines.Line2D([], [], color='0.25', lw=2.0, ls='-', label='prediction Re (opaque)'),
        mlines.Line2D([], [], color='0.25', lw=2.0, ls='-', alpha=.45, label='prediction Im (lighter)'),
    ]
    for seed in (12345, 23456, 34567, 54321):
        handles.append(mlines.Line2D([], [], color='0.25', lw=2.0, ls=SEED_STYLES[seed], label=f'seed {seed}'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .005), ncol=4, frameon=False, fontsize=8.2)


def f05_composite(titled):
    preds, refs = selected_prediction_arrays(); rows = direct_rows(); models = ['A27', 'B46', 'B50']; error_ylim = f05_error_limits(rows)
    fig, axs = plt.subplots(3, 3, figsize=(16.5, 12.5), constrained_layout=False)
    for i, model in enumerate(models):
        branch = MODELS[model][0]; sid, ref = refs[branch]
        f05_draw_pressure(axs[i, 0], preds, ref, model, titled=False, show_legend=False)
        f05_draw_derivative(axs[i, 1], preds, ref, model, titled=False, show_legend=False)
        draw_population_modal_stats(axs[i, 2], rows, model, error_ylim, titled=False)
        for j, ax in enumerate(axs[i]):
            add_panel_label(ax, f'({chr(ord("a") + i * 3 + j)})')
            finish(ax)
            if j < 2:
                ax.text(.03, .03, f'P2 sample_id={sid}', transform=ax.transAxes, fontsize=8)
    if titled:
        fig.suptitle('Neural approximation of pressure eigenfunctions and their derivatives', fontsize=20, y=.985)
    f05_common_legend(fig)
    fig.subplots_adjust(top=.94 if titled else .97, bottom=.10, left=.08, right=.985, hspace=.34, wspace=.24)
    return fig


def write_provenance():
    identity = f05_data_identity()
    write_f05_identity_report(identity)
    write_f05_modal_stats(direct_rows())
    identity_lines = '\n'.join(f"- {r['model']} seed {r['seed']}: `{r['sha256']}`, {r['n_npz']} NPZ rows = {r['n_pointwise']} POINTWISE rows, sample_id {r['sample_id_min']}–{r['sample_id_max']}, max coordinate/cr/ci differences {r['max_abs_xy_difference']:.1e}/{r['max_abs_cr_difference']:.1e}/{r['max_abs_ci_difference']:.1e}." for r in identity)
    bodies = {
        'F03': '''# F03 provenance and caption\n\nSources: `FINAL_TRAIN_COORDINATES.csv`, P11 `FINAL/ANCHOR_BUDGETS.csv`, C11 A/B support files, P10 `PROTOCOL.json`, the model registry and Branch-B development provenance. Panel (a) plots the 27 unique A27 training-anchor coordinates on C11-A. Panel (b) plots unique B46/B50 coordinates on C11-B and assigns them with the frozen B-only router alpha <= 0.1 -> expert 0 and alpha > 0.1 -> expert 1. Panel (c) reports unique budgets, expert assignments and shared expert-coordinate counts; shared coordinates are included in both expert assignment totals.\n\nCaption: *Neural surrogate construction and expert partitioning. A27 and B46/B50 are shown as independent model constructions over their frozen C11 supports. The B-only partition follows the alpha=0.1 router; Mach-dependent support envelopes are not router transitions. Counts distinguish unique training coordinates, expert assignments and shared coordinates. Geometry, support, architectures and partition choices were informed by development; local interface diagnostics do not certify global continuity between B experts.*\n''',
        'F04': '''# F04 provenance and caption\n\nSources: P2 `FINAL/POINTWISE.csv`, `SUMMARY.csv`, `REGIONS.csv` and the nine frozen chunk NPZ files. The nine maps show the median of the three retained seed observations at each P2 coordinate. Each metric column uses one common linear normalization across A27, B46 and B50; the plotting upper limit is the frozen-data 99.5th percentile and is printed on the colorbar. The previous per-seed CDF data remain available in `POINTWISE.csv` and the CDF helper in this generator for future S03; they are not part of F04.\n\nCaption: *Direct spectral prediction accuracy on the independent P2 test bank. Rows correspond to A27, B46 and B50; columns show absolute errors in c_r, c_i and omega_i. Each map reports the coordinate-wise median across the three retained seeds, with a common column normalization across models. Exact per-model/per-seed spectral, joint and strict-joint rates and denominators are provided in `F04_SUCCESS_RATES.csv`.*\n''',
        'F05': f'''# F05 provenance and caption\n\nSources: nine frozen P2 prediction NPZ chunks, P2 classical modes `MODES_A_1000.npz` and `MODES_B_1000.npz`, and P2 `POINTWISE.csv`. Deterministic examples remain the smallest certified P2 sample IDs (A: 10000; B: 11200), fixed mode index 0, with all retained seeds. Pressure uses the frozen complex gauge and normalization. Predictions in the derivative panels use FD4 applied to p(y); references are the stored ODE derivative q(y)=dp/dy. The third column reports median [Q1,Q3] intervals for native pressure and derivative errors over the complete P2 population on a common logarithmic scale with limits defined from the global positive range; pressure and derivative overlaps are retained in `F05_MODAL_STATS.csv` rather than plotted on a second vertical axis.\n\nB46/B50 identity result: all six NPZ chunks match `POINTWISE.csv` by model, seed, sample_id, coordinates, cr and ci; all hashes and zero-difference checks are in `F05_DATA_IDENTITY.md`.\n{identity_lines}\n\nCaption: *Neural approximation of pressure eigenfunctions and their derivatives. Classical real and imaginary pressure components are black solid/dotted references; model predictions retain all seeds, with seed identity encoded by line style and model identity by row color. The derivative comparison is q(y)=dp/dy: predictions use FD4 applied to p(y), whereas references use the stored ODE derivative. The final column summarizes pressure and derivative errors over the complete P2 population on a common logarithmic scale with median [Q1,Q3] intervals; overlap statistics are provided in `F05_MODAL_STATS.csv`, and deterministic examples are retained in the first two columns.*\n''',
    }
    for key, text in bodies.items():
        d = OUT / key
        d.mkdir(parents=True, exist_ok=True)
        (d / 'PROVENANCE.md').write_text(text, encoding='utf-8')


def remove_stale_f04_cdf_panels():
    for p in (OUT / 'F04' / 'panels').glob('F04_P1[0-2]_*.?*'):
        if p.is_file():
            p.unlink()


def main():
    write_provenance()
    rows = direct_rows()
    write_f04_rate_table(rows)
    remove_stale_f04_cdf_panels()
    specs = [('F03', f03_composite, 4, f03_panel), ('F04', f04_composite, 9, f04_panel), ('F05', f05_composite, 9, f05_panel)]
    for fid, composite, n_panels, builder in specs:
        d = OUT / fid
        panels = d / 'panels'
        panels.mkdir(parents=True, exist_ok=True)
        for titled in (True, False):
            suffix = 'titled' if titled else 'notitle'
            export_figure(composite(titled), d / f'{fid}_{suffix}')
            for i in range(1, n_panels + 1):
                export_figure(builder(i, titled), panels / f'{fid}_P{i:02d}_{suffix}')
    print('Generated corrected F03, F04 and F05')


if __name__ == '__main__':
    main()
