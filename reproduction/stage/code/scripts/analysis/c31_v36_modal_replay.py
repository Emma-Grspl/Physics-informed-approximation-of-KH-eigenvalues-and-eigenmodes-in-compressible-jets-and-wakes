#!/usr/bin/env python3
"""C31 V36: modal-only replay and OFFLINE V19 matching for frozen V33 roots.

No shooting/root finding, no PINN inference, no training.  Do not change V19/V20/V33.
--run-chunk reads only V33 (never V19); --score reads V19 only AFTER replay.
A reference-relative agreement is not an independent classical QC certificate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'results/analysis'
V19 = BASE / 'C31_V19_FINAL_TEST_AB_2000_V1'
V33 = BASE / 'C31_V33_V19_PINN_SEEDED_4000_V1'
OUT = BASE / 'C31_V36_V19_MODAL_REPLAY_V1'
V36_NAME = 'C31_V36_V19_MODAL_REPLAY_V1'
MODAL_GRID = np.linspace(0.0, 15.0, 376)


def require(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def js_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f'Not JSON-serializable: {type(x)!r}')


def json_data(x):
    return (json.dumps(x, sort_keys=True, indent=2, allow_nan=False,
                       default=js_default) + '\n').encode('utf-8')


def get_v33():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'code/src'))
    sys.path.insert(0, str(ROOT / 'code/scripts/analysis'))
    import c31_v33_v19 as v33
    require(v33.OUT.resolve() == V33.resolve(), 'Unexpected original V33 path')
    return v33


def category(r):
    if bool(r['numeric_qc']):
        return 'ORIGINAL_V33_PASS'
    if r.get('cr') is None or r.get('ci') is None:
        return 'NO_STORED_ROOT'
    bad = {k for k, v in (r.get('qc') or {}).items() if v is False}
    if bad:
        return 'FAILED_QC_' + '_'.join(sorted(bad)).upper()
    return str(r.get('reason') or 'OTHER_FAILURE')


def assert_row(r, i):
    sid = int(r['sample_id'])
    require(sid == i, f'Wrong sample_id: {sid} instead of {i}')
    require(r['branch'] == ('A' if i < 2000 else 'B'), f'Wrong branch {sid}')
    require(math.isfinite(float(r['Mach'])) and math.isfinite(float(r['alpha'])),
            f'Nonfinite geometry {sid}')
    if (r.get('cr') is None) != (r.get('ci') is None):
        raise RuntimeError(f'Partial V33 root at {sid}')


def audit_sources(full=False):
    v33 = get_v33()
    require(V33.joinpath('scores/SUMMARY_V33.json').is_file(), 'V33 not final-scored')
    if full:
        v33.preflight()  # checks frozen source, V19, V20, V22 identities
        for chunk in range(200):
            d, original_modes = v33.get_chunk(chunk)
            require(d['n_points'] == 20 and original_modes.shape == (20, 376),
                    f'V33 chunk {chunk} is incomplete')
            for j, row in enumerate(d['pointwise']):
                assert_row(row, chunk * 20 + j)
    print('V36 PREFLIGHT PASS: frozen V33 references and 4000 V19 IDs verified')
    print('V36 PLAN: preserve 2328 original V33 accepted modes, reconstruct only 1648')
    print('           discarded modes with stored root; 24 points have no stored root.')
    print('NO root shooting, NO PINN, NO modification of V19/V20/V33.')


def output_dir(chunk):
    return OUT / 'raw' / f'chunk_{chunk:03d}'


def load_output(chunk, verify_original=True):
    v33 = get_v33()
    loc = output_dir(chunk)
    rep_path = loc / 'report.json'
    modes_path = loc / 'modes.npz'
    require(rep_path.is_file() and modes_path.is_file(), f'Missing V36 chunk {chunk}')
    report = json.loads(rep_path.read_text(encoding='utf-8'))
    require(report['campaign'] == V36_NAME and report['chunk'] == chunk
            and report['n_points'] == 20, f'Invalid V36 metadata chunk {chunk}')
    require(report['modes_sha256'] == sha(modes_path),
            f'Corrupt V36 modes chunk {chunk}')
    require(report['v33_report_sha256'] == sha(V33 / 'raw' / f'chunk_{chunk:03d}' / 'report.json')
            and report['v33_modes_sha256'] == sha(V33 / 'raw' / f'chunk_{chunk:03d}' / 'modes.npz'),
            f'Original V33 source has changed chunk {chunk}')
    if verify_original:
        v33.get_chunk(chunk)  # verifies original solver/model sources too
    with np.load(modes_path, allow_pickle=False) as z:
        ids = np.asarray(z['sample_id'], dtype=int)
        y = np.asarray(z['y'], dtype=float)
        modes = np.asarray(z['p_real'], dtype=float) + 1j * np.asarray(z['p_imag'], dtype=float)
    require(np.array_equal(ids, np.arange(chunk * 20, chunk * 20 + 20)),
            f'V36 IDs mismatch {chunk}')
    require(np.array_equal(y, MODAL_GRID) and modes.shape == (20, 376),
            f'V36 modes shape/grid {chunk}')
    require(len(report['pointwise']) == 20, f'V36 pointwise count {chunk}')
    for j, item in enumerate(report['pointwise']):
        require(int(item['sample_id']) == int(ids[j]), f'V36 row mismatch {chunk}:{j}')
        available = item['status'] in ('REUSED_V33_QC_MODE', 'RECONSTRUCTED_FROM_V33_ROOT')
        require(bool(np.isfinite(modes[j]).all()) == available,
                f'V36 availability/mode mismatch {chunk}:{j}')
    return report, modes


def run_chunk(chunk):
    require(0 <= chunk < 200, 'Expected chunk index 0..199')
    dest = output_dir(chunk)
    if dest.exists():
        load_output(chunk)
        print(f'V36 ALREADY COMPLETE AND VERIFIED: chunk={chunk}; no recomputation')
        return
    require(not dest.is_symlink(), f'Unexpected symlink {dest}')
    v33 = get_v33()
    d, original_modes = v33.get_chunk(chunk)
    require(d['n_points'] == 20, f'V33 incorrect length {chunk}')

    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    import c31_onepoint_run_v2 as core
    require(np.array_equal(core.Y, MODAL_GRID), 'Solver grid changed')
    outmodes, pointwise = [], []
    for j, row in enumerate(d['pointwise']):
        sid = chunk * 20 + j
        assert_row(row, sid)
        mode = np.full((376,), np.nan + 1j * np.nan, dtype=np.complex128)
        status = None
        diag_match = None
        error = None
        if bool(row['numeric_qc']):
            mode = np.asarray(original_modes[j], dtype=np.complex128)
            require(mode.shape == (376,) and np.isfinite(mode).all(),
                    f'Original V33 accepted mode missing {sid}')
            status = 'REUSED_V33_QC_MODE'
        elif row.get('cr') is not None and row.get('ci') is not None:
            core.MACH = float(row['Mach'])
            core.ALPHA = float(row['alpha'])
            z = complex(float(row['cr']), float(row['ci']))
            require(np.isfinite([z.real, z.imag]).all(), f'Bad frozen root {sid}')
            try:
                # modal reconstruction ONLY. Never call shooting_one/solve_with_fallbacks.
                rec, diagnostic = core.reconstruct(row['branch'], z.real, z.imag)
                rec = np.asarray(rec, dtype=np.complex128)
                require(rec.shape == (376,) and np.isfinite(rec).all()
                        and np.max(abs(rec)) > 0, f'Bad modal reconstruction {sid}')
                mode = rec
                diag_match = float(diagnostic['match']['complex_gamma_mismatch_at_match'])
                require(math.isfinite(diag_match), f'Nonfinite matching diagnostic {sid}')
                status = 'RECONSTRUCTED_FROM_V33_ROOT'
            except Exception as exc:
                error = repr(exc)
                status = 'REPLAY_EXCEPTION'
        else:
            status = 'NO_STORED_ROOT'
        outmodes.append(mode)
        pointwise.append({
            'sample_id': sid, 'branch': row['branch'], 'Mach': row['Mach'], 'alpha': row['alpha'],
            'status': status, 'legacy_numeric_qc': bool(row['numeric_qc']),
            'legacy_reason': row.get('reason'), 'category': category(row),
            'root_cr': row.get('cr'), 'root_ci': row.get('ci'),
            'matching_mismatch_replayed': diag_match,
            'reconstruction_exception': error,
        })
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='._v36_', dir=dest.parent))
    try:
        npz = tmp / 'modes.npz'
        with npz.open('xb') as f:
            np.savez_compressed(f, sample_id=np.arange(chunk * 20, chunk * 20 + 20, dtype=np.int64),
                                y=MODAL_GRID, p_real=np.stack(outmodes).real,
                                p_imag=np.stack(outmodes).imag)
        counts = Counter(x['status'] for x in pointwise)
        rep = {
            'campaign': V36_NAME, 'chunk': chunk,
            'branch': 'A' if chunk < 100 else 'B', 'n_points': 20,
            'method': 'modal-only replay from stored V33 roots; no root solver, no PINN',
            'v33_report_sha256': sha(V33 / 'raw' / f'chunk_{chunk:03d}' / 'report.json'),
            'v33_modes_sha256': sha(V33 / 'raw' / f'chunk_{chunk:03d}' / 'modes.npz'),
            'modes_sha256': sha(npz), 'counts': dict(counts),
            'reference_values_accessed_during_reconstruction': False,
            'pointwise': pointwise,
        }
        with (tmp / 'report.json').open('xb') as f:
            f.write(json_data(rep))
        require(not dest.exists(), 'V36 race condition destination exists')
        tmp.rename(dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print(f'V36 CHUNK COMPLETE {chunk}: {dict(counts)}', flush=True)


def stats(vals):
    if not vals:
        return None
    arr = np.asarray(vals, dtype=float)
    require(np.isfinite(arr).all(), 'Nonfinite statistics')
    return {'n': len(arr), 'mean': float(arr.mean()),
            'p50': float(np.median(arr)), 'p95': float(np.quantile(arr, .95)),
            'max': float(arr.max())}


def load_references():
    results = {}
    for b, start in (('A', 0), ('B', 2000)):
        with (V19 / f'TEST_{b}_2000.csv').open(newline='', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == 2000, f'Incomplete V19 refs {b}')
        with np.load(V19 / f'MODES_{b}_2000.npz', allow_pickle=False) as z:
            ids = np.asarray(z['sample_id'], dtype=int)
            y = np.asarray(z['y'], dtype=float)
            p = np.asarray(z['p_real'], dtype=float) + 1j * np.asarray(z['p_imag'], dtype=float)
        require(np.array_equal(ids, np.arange(start, start + 2000)), f'V19 modal IDs {b}')
        require(np.array_equal(y, MODAL_GRID) and p.shape == (2000, 376),
                f'V19 modal grid/shape {b}')
        for k, r in enumerate(rows):
            sid = start + k
            require(int(r['sample_id']) == sid and r['reference_status'] == 'VALIDEE',
                    f'Uncertified V19 row {sid}')
            require(np.isfinite(p[k]).all() and np.max(abs(p[k])) > 0,
                    f'Nonfinite V19 mode {sid}')
            results[sid] = (r, p[k])
    return results


def score():
    audit_sources(full=True)
    require(not (OUT / 'scores').exists(), 'V36 scores already exist; no overwrite')
    references = load_references()  # first time reference values enter: OFFLINE scoring
    v33 = get_v33()
    allrows = {'A': [], 'B': []}
    for chunk in range(200):
        d, modes = load_output(chunk)
        orig, _ = v33.get_chunk(chunk)
        for j, item in enumerate(d['pointwise']):
            sid = chunk * 20 + j
            r = orig['pointwise'][j]
            ref, pref = references[sid]
            require(float(ref['Mach']) == float(item['Mach']) == float(r['Mach']) and
                    float(ref['alpha']) == float(item['alpha']) == float(r['alpha']) and
                    ref['branch'] == item['branch'] == r['branch'],
                    f'Identity mismatch for V19/V33/V36 {sid}')
            has_root = r.get('cr') is not None and r.get('ci') is not None
            root_abs = None
            root_close = False
            if has_root:
                zroot = complex(float(r['cr']), float(r['ci']))
                zref = complex(float(ref['cr_ref']), float(ref['ci_ref']))
                root_abs = float(abs(zroot - zref))
                root_close = bool(root_abs < 1e-5)
            available = bool(np.isfinite(modes[j]).all())
            phase_l2 = shape_l2 = tail_mode = None
            modal_close = False
            if available:
                pp = modes[j]
                ov = np.vdot(pref, pp)
                rot = np.exp(-1j * np.angle(ov))
                phase_l2 = float(np.linalg.norm(pp * rot - pref) / np.linalg.norm(pref))
                denom = np.vdot(pp, pp)
                require(abs(denom) > 0, f'Zero candidate norm {sid}')
                scale = np.vdot(pp, pref) / denom
                shape_l2 = float(np.linalg.norm(pp * scale - pref) / np.linalg.norm(pref))
                tail_mode = float(abs(pp[-1]) / np.max(abs(pp)))
                require(math.isfinite(phase_l2) and math.isfinite(shape_l2),
                        f'Nonfinite modal score at {sid}')
                modal_close = bool(phase_l2 < 0.07)
            allrows[r['branch']].append({
                'sample_id': sid, 'branch': r['branch'], 'Mach': r['Mach'], 'alpha': r['alpha'],
                'original_v33_numeric_qc': bool(r['numeric_qc']),
                'original_v33_reason': r['reason'],
                'original_v33_boundary_qc': (r.get('qc') or {}).get('boundary'),
                'original_v33_matching_qc': (r.get('qc') or {}).get('matching'),
                'original_v33_independent_residual': r.get('independent_residual'),
                'original_v33_root_residual': r.get('root_residual'),
                'root_stored': has_root, 'root_abs_delta_v19': root_abs,
                'root_match_abs_lt_1e_5': root_close,
                'modal_status': item['status'], 'modal_reconstruction_error': item['reconstruction_exception'],
                'modal_phase_l2_v19': phase_l2, 'modal_shape_l2_v19': shape_l2,
                'modal_match_lt_7pct': modal_close,
                'reference_tail': float(abs(pref[-1]) / np.max(abs(pref))),
                'candidate_tail': tail_mode,
                'matching_mismatch_replayed': item['matching_mismatch_replayed'],
                'offline_target_eigenpair_match': bool(root_close and modal_close),
                'historical_shooting_elapsed_ms': r.get('shooting_elapsed_ms'),
                'historical_combined_ms': r.get('total_combined_ms'),
            })
    summary = {'campaign': V36_NAME,
               'source_v33': 'C31_V33_V19_PINN_SEEDED_4000_V1',
               'references': 'V19 frozen certified eigenpairs, used for OFFLINE scoring only',
               'success_definition_offline': 'abs eigenvalue error <1e-5 AND phase-aligned modal L2 <0.07',
               'caveat': 'Offline V19 agreement is NOT a replacement for numerical/independent QC. Original V33 QC retained separately. No new full end-to-end shooting timing was performed.',
               'branches': {}}
    for b in 'AB':
        a = allrows[b]
        require(len(a) == 2000 and [r['sample_id'] for r in a] ==
                list(range(0 if b == 'A' else 2000, 2000 if b == 'A' else 4000)),
                f'Scored coverage incomplete {b}')
        original_ok = [r for r in a if r['original_v33_numeric_qc']]
        replayed = [r for r in a if r['modal_status'] == 'RECONSTRUCTED_FROM_V33_ROOT']
        agreements = [r for r in a if r['offline_target_eigenpair_match']]
        summary['branches'][b] = {
            'n': 2000,
            'original_v33_full_numeric_qc': len(original_ok),
            'v36_original_modes_reused': sum(r['modal_status'] == 'REUSED_V33_QC_MODE' for r in a),
            'v36_failed_modes_reconstructed': len(replayed),
            'v36_reconstruction_exceptions': sum(r['modal_status'] == 'REPLAY_EXCEPTION' for r in a),
            'no_stored_root': sum(r['modal_status'] == 'NO_STORED_ROOT' for r in a),
            'stored_roots_with_abs_error_lt_1e_5': sum(r['root_match_abs_lt_1e_5'] for r in a),
            'offline_eigenpair_agreement': len(agreements),
            'offline_eigenpair_agreement_percent': 100 * len(agreements)/2000,
            'offline_pairs_on_v33_failures': sum(r['offline_target_eigenpair_match'] and
                                                 not r['original_v33_numeric_qc'] for r in a),
            'phase_l2_on_all_reconstructed': stats([r['modal_phase_l2_v19'] for r in replayed if
                                                   r['modal_phase_l2_v19'] is not None]),
            'phase_l2_on_offline_agreements': stats([r['modal_phase_l2_v19'] for r in agreements]),
            'modal_status_breakdown': dict(Counter(r['modal_status'] for r in a)),
            'original_failure_reason_breakdown': dict(Counter(r['original_v33_reason']
                for r in a if not r['original_v33_numeric_qc'])),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='._v36_scores_', dir=OUT))
    try:
        for b in 'AB':
            p = tmp / f'POINTWISE_MODAL_REPLAY_{b}_2000.csv'
            with p.open('x', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(allrows[b][0]))
                writer.writeheader()
                writer.writerows(allrows[b])
            summary['branches'][b]['scored_csv_sha256'] = sha(p)
        with (tmp / 'SUMMARY_V36.json').open('xb') as f:
            f.write(json_data(summary))
        with (tmp / 'README_RESULTS.md').open('x', encoding='utf-8') as f:
            f.write('# C31 V36 — offline eigenpair agreement on V19\n\n')
            f.write('No new shooting roots; original V33 timed results preserved.\n\n')
            f.write('| Branch | Original V33 full QC | Offline V19 pair agreement | No root | Modal reconstruction exception |\n')
            f.write('|---|---:|---:|---:|---:|\n')
            for b in 'AB':
                s = summary['branches'][b]
                f.write(f"| {b} | {s['original_v33_full_numeric_qc']}/2000 | "
                        f"{s['offline_eigenpair_agreement']}/2000 | "
                        f"{s['no_stored_root']} | {s['v36_reconstruction_exceptions']} |\n")
            f.write('\nReference agreement is not an independent numerical certificate.\n')
        tmp.rename(OUT / 'scores')
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    for b in 'AB':
        s = summary['branches'][b]
        print(f"V36 {b}: V33_QC={s['original_v33_full_numeric_qc']}/2000 "
              f"V19_OFFLINE_PAIRS={s['offline_eigenpair_agreement']}/2000 "
              f"RECONSTRUCTED={s['v36_failed_modes_reconstructed']} "
              f"EXCEPTIONS={s['v36_reconstruction_exceptions']} "
              f"NO_ROOT={s['no_stored_root']}")
    print('V36 OFFLINE SCORE COMPLETE', OUT / 'scores/SUMMARY_V36.json')


def status():
    n = 0
    counts = Counter()
    bad = []
    for chunk in range(200):
        if not output_dir(chunk).exists():
            continue
        try:
            d, _ = load_output(chunk, verify_original=False)
            n += 1
            counts.update(d['counts'])
        except Exception as e:
            bad.append((chunk, repr(e)))
    print(f'V36 STATUS {n}/200 chunks, {20*n}/4000 points; counts={dict(counts)}')
    print('V36 CORRUPT CHUNKS:', bad[:10])
    print('V36 SCORES READY:', (OUT / 'scores/SUMMARY_V36.json').is_file())
    if bad:
        raise RuntimeError('Corrupt V36 chunks — investigate, do not overwrite')


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight', action='store_true')
    g.add_argument('--run-chunk', type=int)
    g.add_argument('--status', action='store_true')
    g.add_argument('--score', action='store_true')
    args = p.parse_args()
    if args.preflight:
        audit_sources(full=True)
    elif args.run_chunk is not None:
        run_chunk(args.run_chunk)
    elif args.status:
        status()
    else:
        score()


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('V36 STOP:', repr(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
