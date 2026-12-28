#!/usr/bin/env python3
"""Read-only P2 shooting audit/export. Standard library only; no numerical solve."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED = {
    'plan_sha256': 'cdde3a32ebbe4a5ed4ad3bcb90fc2bc0c40f6fd0f4c4e194b64e1194a3fb4cbf',
    'numerical_freeze_sha256': 'e0a3318b6bbddafb6add17b091841505f2ee71c7cd03c568c37629b9e3b26993',
    'worker_sha256': 'e522167c6a1bffd7531ce13a5237fec9652be4cc559b55814d708014da63c894',
    'protocol_sha256': 'af1e6531b5995cd22a953995e15120e798bad29270b87f8cfcc840290bdf58fb',
    'reference_manifest_sha256': '90001970822b0ebd88f86546d2193a11455013aecbfc15137f9ae6acf46b4922',
    'physical_attempts': 26055,
    'tasks': 815,
    'neural_failures': 5,
    'artifacts': {
        'ALIAS_MAP.csv': 'fd9f3caf2d2f6f5fdbfee89e316564a4ad3e7a51cb7afb71f3b48efb2c197059',
        'NUMERICAL_DIAGNOSTICS.jsonl': '54a70eaa7e542b58f8b536b46206fac11d31fe35930946394f21e9eeebe2c212',
        'PHYSICAL_ATTEMPTS.csv': '080143601c3be11ce57a880bec941bd5060d9fc412241191c22eb1f752b9788e',
        'PIPELINES.csv': '5607abf55655c7f8138540e7ba4ad4bd5e3352ea73250ed802c3d55790b56db2',
        'POINTWISE.csv': 'af4a2f9d76deb78636d4cc3741baa8d8b151b9470d939ccffb227078afa73889',
        'POOLED.csv': 'f1a9c9730d06c1c586a395bd06644f62074dd9812984b8ed5122437bf48f0143',
        'REGIONS.csv': 'f9968a57d2ee206aca9039288531917eba82423db431c002d7f86a922a49d142',
        'SUMMARY.csv': '3f3a0b55cf43d591a9962035c3a5c557b92b0f1869a6973bef37fc8678198773',
    },
}
NAME = 'PARTIII_P2_SHOOTING_REVIEW_V1'


def need(ok, message):
    if not ok:
        raise RuntimeError('P2_REVIEW_STOP: ' + str(message))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify(path, digest):
    need(Path(path).is_file() and sha(path) == digest, 'SHA ' + str(path))


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline='') as f:
        yield from csv.DictReader(f)


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def csvwrite(path, rr, fields=None):
    if fields is None:
        need(bool(rr), 'CSV headers')
        fields = list(rr[0])
    with Path(path).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rr)


def flag(value):
    need(value in ('True', 'False'), 'boolean CSV field ' + str(value))
    return value == 'True'


def key(r):
    return tuple(str(r[k]) for k in ('model', 'method', 'seed', 'sample_id'))


def numeric_key(r):
    return (r['branch'], int(r['sample_id']), *(float(r[k]) for k in ('Mach', 'alpha', 'seed_cr', 'seed_ci')))


def quantile(values, q):
    a = sorted(values)
    need(bool(a) and all(math.isfinite(x) and x >= 0 for x in a), 'timing values')
    i = (len(a) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return a[lo] + (i - lo) * (a[hi] - a[lo])


def cause(r):
    if not flag(r['raw_root_accepted']):
        return 'NO_ACCEPTED_ROOT'
    if not flag(r['raw_modal_available']):
        return 'NO_RAW_MODE'
    if not flag(r['numerically_certified']):
        return 'NUMERICAL_CERTIFICATION_' + r['cert_status']
    if not flag(r['spectral']):
        return 'CERTIFIED_ROOT_DIFFERS_FROM_REFERENCE'
    if not flag(r['native_modal']):
        return 'MODAL_THRESHOLD_FAILURE'
    raise RuntimeError('P2_REVIEW_STOP: inconsistent joint failure')


def export_review(work, expected=EXPECTED):
    work = work.resolve()
    run = work / 'PARTIII_P2_SHOOTING_RUN_V1_20261219'
    kit = work / 'PARTIII_P2_SHOOTING_V1'
    archive = work / (NAME + '.tar.gz')
    sidecar = archive.with_name(archive.name + '.sha256')
    if archive.exists():
        need(sidecar.is_file(), 'existing archive has no receipt')
        digest, name = sidecar.read_text().strip().split('  ', 1)
        need(name == archive.name, 'existing receipt filename')
        verify(archive, digest)
        print('EXISTING_REVIEW_ARCHIVE_SHA_PASS', archive, flush=True)
        return archive

    for line in (kit / 'BUNDLE.sha256').read_text().splitlines():
        h, name = line.split('  ', 1)
        need(not Path(name).is_absolute() and '..' not in Path(name).parts, 'bundle path')
        verify(kit / name, h)
    verify(kit / 'shoot.py', expected['worker_sha256'])
    verify(kit / 'PROTOCOL.json', expected['protocol_sha256'])
    verify(run / 'PLAN.json', expected['plan_sha256'])
    need(read(run / 'PLAN_SHA.json')['sha256'] == expected['plan_sha256'], 'plan seal')
    verify(run / 'NUMERICAL_FREEZE.json', expected['numerical_freeze_sha256'])
    p = read(run / 'PLAN.json')
    frozen = read(run / 'NUMERICAL_FREEZE.json')
    final = run / 'FINAL'
    m = read(final / 'MANIFEST.json')
    need(m['status'] == 'P2_SHOOTING_SCORED_COMPLETE', 'final status')
    for k in ('plan_sha256', 'numerical_freeze_sha256', 'worker_sha256', 'protocol_sha256', 'reference_manifest_sha256'):
        need(m[k] == expected[k], 'final binding ' + k)
    need(m['artifacts'] == expected['artifacts'], 'reported artifact bindings')
    need(m['logical_attempts'] == m['primary_rows'] == 27000 and m['pipeline_rows'] == 81000, 'logical counts')
    need(m['physical_attempts'] == p['physical_count'] == expected['physical_attempts'], 'physical count')
    need(m['exact_aliases'] == 27000 - p['physical_count'], 'alias count')
    need(m['training_updates'] == m['model_inference'] == 0 and not m['reference_labels_in_workers'] and not m['reserve_used'], 'scope')
    need(p['worker_sha256'] == m['worker_sha256'] and p['protocol_sha256'] == m['protocol_sha256'], 'plan runtime')
    need(p['bundle_sha256'] == sha(kit / 'BUNDLE.sha256'), 'kit seal')
    for n, h in p['inputs'].items():
        verify(run / n, h)
    for n, h in m['artifacts'].items():
        verify(final / n, h)
    print('FINAL_ARTIFACTS_AND_INPUTS_SHA_PASS', flush=True)

    primary = list(rows(final / 'POINTWISE.csv'))
    lookup = {key(r): r for r in primary}
    need(len(primary) == len(lookup) == 27000, 'primary coverage')
    logical = list(rows(run / 'INITIALIZATIONS.csv'))
    need(len(logical) == 27000 and {key(r) for r in logical} == set(lookup), 'initialization coverage')
    for r in logical:
        need(numeric_key(r) == numeric_key(lookup[key(r)]), 'effective initialization identity')
    failures = [dict(r, failure_cause=cause(r)) for r in primary if r['method'] == 'PINN_SEEDED' and not flag(r['joint'])]
    need(len(failures) == expected['neural_failures'], 'reported neural failure count')
    failure_ids = {int(r['physical_id']) for r in failures}
    all_causes = Counter((r['model'], r['method'], r['seed'], cause(r)) for r in primary if not flag(r['joint']))
    aliases = list(rows(final / 'ALIAS_MAP.csv'))
    need(len(aliases) == 27000 and len({key(r) for r in aliases}) == 27000, 'alias coverage')
    plan_aliases = {k: int(i) for i, keys in p['aliases'].items() for k in keys}
    need(len(plan_aliases) == 27000, 'plan alias identity')
    for r in aliases:
        i = int(r['physical_id'])
        need(i == int(lookup[key(r)]['physical_id']) == plan_aliases['|'.join(key(r))], 'alias mapping')
        need(numeric_key(r) == numeric_key(p['physical'][i]), 'alias numerical input')
    need(sum(1 for _ in rows(final / 'PHYSICAL_ATTEMPTS.csv')) == p['physical_count'], 'physical table count')
    groups = list(rows(final / 'SUMMARY.csv'))
    need(len(groups) == 27 and all(int(r['n']) == 1000 for r in groups), 'group denominators')

    # Validate raw output identities and hashes without importing project code.
    need(len(p['tasks']) == expected['tasks'] and len(frozen['chunks']) == expected['tasks'], 'task count')
    need(frozen['plan_sha256'] == m['plan_sha256'] and frozen['worker_sha256'] == m['worker_sha256'], 'numerical seal')
    need(frozen['initializations_sha256'] == sha(run / 'INITIALIZATIONS.csv'), 'frozen initializations')
    gate = read(run / 'PILOT_GATE.json')
    need(gate['status'] == 'P2_SHOOTING_PILOT_EXECUTION_PASS' and gate['plan_sha256'] == m['plan_sha256'], 'pilot gate')
    seen = set()
    status_counts = Counter()
    failure_diags = []
    selected_tasks = set()
    cpu_counts = Counter()
    source_hashes = {}
    for task, indices in enumerate(p['tasks']):
        d = run / 'chunks' / f'{task:04d}'
        h = frozen['chunks'][str(task)]
        verify(d / 'RESULT.json', h['result_sha256'])
        z = read(d / 'RESULT.json')
        need(z['task'] == task and z['plan_sha256'] == m['plan_sha256'] and z['worker_sha256'] == m['worker_sha256'], 'chunk identity')
        need(z['reference_labels_read'] is False and z['model_inference'] == z['training_updates'] == 0, 'worker scope')
        need(z['mode_sha256'] == h['mode_sha256'], 'mode digest binding')
        verify(d / 'MODES.npz', h['mode_sha256'])
        need([r['physical_id'] for r in z['results']] == indices, 'task coverage')
        if task in p['pilot_tasks']:
            need(gate['chunks'][str(task)] == h['result_sha256'], 'pilot reuse')
        source_hashes[str(task)] = h
        for item in z['results']:
            i = item['physical_id']
            need(i not in seen and item['input'] == p['physical'][i], 'physical identity')
            seen.add(i)
            v, c = item['shoot'], item['cert']
            need(v['seed_cr'] == item['input']['seed_cr'] and v['seed_ci'] == item['input']['seed_ci'], 'executed seed')
            need(not (c['original_certified'] and c['refined_certified']), 'exclusive certificate')
            for logical_name in p['aliases'][str(i)]:
                scored = lookup[tuple(logical_name.split('|'))]
                need(scored['cert_status'] == c['status'], 'scored certificate status')
                need(flag(scored['numerically_certified']) == bool(c['original_certified'] or c['refined_certified']), 'scored certificate flag')
                need(flag(scored['raw_root_accepted']) == v['root_accepted'] and flag(scored['raw_modal_available']) == v['modal_available'], 'scored raw flags')
            for name in ('total_s', 'shoot_s', 'mode_s', 'independent_s'):
                need(math.isfinite(v[name]) and v[name] >= 0, 'raw timing')
            for name in ('certification_s', 'refinement_extra_s'):
                need(math.isfinite(c[name]) and c[name] >= 0, 'certification timing')
            status_counts[c['status']] += 1
            cpu_counts[z['environment']['cpu']] += 1
            if i in failure_ids:
                failure_diags.append(dict(physical_id=i, task=task, result=item, environment=z['environment']))
                selected_tasks.add(task)
        if (task + 1) % 100 == 0:
            print('CHUNK_SHA_PASS', task + 1, '/', len(p['tasks']), flush=True)
    need(seen == set(range(p['physical_count'])), 'all physical attempts present')
    need({r['physical_id'] for r in failure_diags} == failure_ids, 'failure diagnostics')
    print('ALL_CHUNK_SHA_PASS', len(p['tasks']), flush=True)

    # Summaries retain logical denominators and shared physical timing IDs.
    accum = defaultdict(lambda: dict(n=0, joint=0, spectral=0, certified=0, strict=0, permissive=0, times=[], physical=set()))
    found = set()
    for r in rows(final / 'PIPELINES.csv'):
        k = key(r)
        phase = r['pipeline']
        need(k in lookup and phase in ('original', 'original_certified', 'augmented'), 'pipeline row')
        need((k, phase) not in found, 'pipeline duplicate')
        found.add((k, phase))
        base = lookup[k]
        need(r['physical_id'] == base['physical_id'], 'pipeline alias link')
        if phase == 'augmented':
            need(all(r[n] == base[n] for n in ('joint', 'spectral', 'cert_status', 'numerical_pipeline_s')), 'primary pipeline identity')
        g = accum[(r['model'], r['method'], r['seed'], phase)]
        g['n'] += 1
        for name, field in [('joint','joint'), ('spectral','spectral_pipeline_pass'), ('certified','numerically_certified'), ('strict','strict_joint'), ('permissive','permissive_joint')]:
            g[name] += int(flag(r[field]))
        g['times'].append(float(r['numerical_pipeline_s']))
        g['physical'].add(int(r['physical_id']))
    need(len(found) == 81000 and len(accum) == 81 and all(g['n'] == 1000 for g in accum.values()), 'three pipeline views')
    summaries = []
    for k, g in sorted(accum.items()):
        summaries.append(dict(zip(('model','method','seed','pipeline'), k), n=g['n'], joint_pass=g['joint'], joint_rate=g['joint']/g['n'], spectral_pipeline_pass=g['spectral'], numerically_certified=g['certified'], strict_joint_pass=g['strict'], permissive_joint_pass=g['permissive'], n_unique_physical_within_group=len(g['physical']), numerical_seconds_median=quantile(g['times'], .5), numerical_seconds_p95=quantile(g['times'], .95)))

    reference = Path(p['reference'])
    verify(reference / 'MANIFEST.json', m['reference_manifest_sha256'])
    rm = read(reference / 'MANIFEST.json')
    for n, h in rm['artifacts'].items():
        verify(reference / n, h)
    direct = Path(p['direct'])
    for n, h in read(kit / 'DIRECT_INPUT_BINDINGS.json').items():
        verify(direct / n, h)
    dm = read(direct / 'FINAL/MANIFEST.json')
    for n in ('POINTWISE.csv', 'SUMMARY.csv', 'POOLED.csv', 'REGIONS.csv'):
        verify(direct / 'FINAL' / n, dm['artifacts'][n])

    with tempfile.TemporaryDirectory(prefix='.P2_SHOOTING_REVIEW_', dir=run) as scratch:
        root = Path(scratch) / NAME
        root.mkdir()
        def copy(src, dest, digest=None):
            target = root / dest
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
            verify(target, digest if digest is not None else sha(src))
        for n in ('PLAN.json','PLAN_SHA.json','NUMERICAL_FREEZE.json','PILOT_GATE.json','INITIALIZATIONS.csv','QUERY_COORDINATES.csv','COUNTS.json'):
            copy(run / n, n)
        for f in sorted(run.glob('*_JOBID.txt')):
            copy(f, f.name)
        for n, h in m['artifacts'].items():
            copy(final / n, 'FINAL/' + n, h)
        copy(final / 'MANIFEST.json', 'FINAL/MANIFEST.json')
        for task in range(len(p['tasks'])):
            d = run / 'chunks' / f'{task:04d}'
            copy(d / 'RESULT.json', f'chunks/{task:04d}/RESULT.json', source_hashes[str(task)]['result_sha256'])
            if task in selected_tasks:
                copy(d / 'MODES.npz', f'chunks/{task:04d}/MODES.npz', source_hashes[str(task)]['mode_sha256'])
        for line in (kit / 'BUNDLE.sha256').read_text().splitlines():
            h, n = line.split('  ', 1)
            copy(kit / n, 'KIT/' + n, h)
        copy(kit / 'BUNDLE.sha256', 'KIT/BUNDLE.sha256')
        for n in ('MANIFEST.json','SPECTRUM_CERTIFIED.csv','SUMMARY.csv'):
            copy(reference / n, 'REFERENCE/' + n)
        for n in ('MANIFEST.json','POINTWISE.csv','SUMMARY.csv','POOLED.csv','REGIONS.csv'):
            copy(direct / 'FINAL' / n, 'DIRECT/' + n)
        (root / 'ANALYSIS').mkdir()
        csvwrite(root / 'ANALYSIS/NEURAL_FAILURES.csv', failures, list(primary[0]) + ['failure_cause'])
        csvwrite(root / 'ANALYSIS/PIPELINE_SUMMARY.csv', summaries)
        csvwrite(root / 'ANALYSIS/FAILURES_BY_GROUP_AND_CAUSE.csv', [dict(model=k[0],method=k[1],seed=k[2],cause=k[3],n=n) for k,n in sorted(all_causes.items())])
        write(root / 'ANALYSIS/NEURAL_FAILURE_DIAGNOSTICS.json', failure_diags)
        write(root / 'EXPORT_MANIFEST.json', dict(status='P2_SHOOTING_COMPACT_EXPORT_VERIFIED',logical_attempts=27000,physical_attempts=p['physical_count'],pipeline_rows=81000,all_chunk_hashes_verified=len(p['tasks']),neural_failures=len(failures),included_mode_chunks=sorted(selected_tasks),excluded_mode_chunks=len(p['tasks'])-len(selected_tasks),certification_counts=dict(status_counts),cpu_physical_counts=dict(cpu_counts),source_final_manifest_sha256=sha(final/'MANIFEST.json'),plan_sha256=m['plan_sha256'],numerical_freeze_sha256=m['numerical_freeze_sha256'],source_chunks=source_hashes,new_shooting=0,training_updates=0,limitations=['Only mode archives of tasks containing neural failures are included. All other mode bytes were hashed on Jean Zay; their RESULT.json and original frozen digests are retained.','No independent rescoring or mathematical re-certification is performed by this export.','Timers cover numerical work and exclude external initialization/inference. Logical aliases are shared observations.']))
        copy(Path(__file__), 'export_review.py')
        files = sorted(f for f in root.rglob('*') if f.is_file())
        (root / 'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.relative_to(root).as_posix()+'\n' for f in files))
        temp_archive = Path(scratch) / archive.name
        with tarfile.open(temp_archive, 'w:gz') as tar:
            tar.add(root, arcname=NAME)
        with tarfile.open(temp_archive, 'r:gz') as tar:
            need(sum(x.isfile() for x in tar.getmembers()) == len(files)+1, 'archive inventory')
        need(not archive.exists() and not sidecar.exists(), 'archive destination exists')
        digest = sha(temp_archive)
        temp_archive.rename(archive)
        sidecar.write_text(digest+'  '+archive.name+'\n')
    print('P2_SHOOTING_REVIEW_EXPORT_PASS', flush=True)
    print('NEURAL_FAILURES', len(failures), flush=True)
    print('ARCHIVE', archive, flush=True)
    print('BYTES', archive.stat().st_size, flush=True)
    print('SHA256', digest, flush=True)
    return archive


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path(os.environ['WORK']) if 'WORK' in os.environ else None)
    args = ap.parse_args()
    need(args.work is not None, 'WORK not defined; pass --work')
    export_review(args.work)
