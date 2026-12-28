"""Run reduced paired-anchor C31 B/C2 pipelines from scratch.
Run from Part_III. Only the final locked candidate sees REF2000.
"""
from pathlib import Path
import argparse, ast, hashlib, importlib.util, json, os, shutil, subprocess, sys, types
import numpy as np
import pandas as pd
import torch
ROOT = Path.cwd().resolve()
sys.path.insert(0, str(ROOT))
BASE = ROOT / 'results/learning/global_pinn'
AN = ROOT / 'results/analysis'
DATA = Path('/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/assets/anchors/C31_B42/C31_B42_C2_N_ABLATION_FINE_V1')
PREP = Path('/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/results/learning/global_pinn/C31_B_C2_N_ABLATION_FINE_PREPARATION_V1')
FREEZE = AN / 'C31_B42_C2_N042_FINAL_3SEEDS_V1'
RUN = Path('/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/results/learning/global_pinn/C31_B_C2_N_ABLATION_FINE_V1')
OLD = ROOT / 'code/scripts/learning/c31_b42_c2_full_seed_pipeline_v1.py'
BUDGETS = (41, 40, 39)
SEEDS = (34567, 12345, 54321)
NAMES = {'pretrain': 'c26_train_v1.py', 'strict': 'c31_b42_strict_joint_v1.py', 'sup': 'c31_b42_supervised_curriculum_v1.py', 'lbfgs': 'c31_b42_lbfgs_capacity_v1.py', 'feas': 'c31_b42_feasibility_v1.py', 'local': 'c31_b42_atlas_c2_local_v1.py', 'physics': 'c31_b42_atlas_c2_physics_v1.py', 'ref': 'c31_b42_c2_direct_ref2000_v2.py', 'modal': 'c31_b42_c2_modal_refinement_v1.py'}
CAMPAIGNS = {'strict': 'C31_B42_STRICT_JOINT_V1', 'sup': 'C31_B42_SUPERVISED_CURRICULUM_V1', 'lbfgs': 'C31_B42_LBFGS_CAPACITY_V1', 'feas': 'C31_B42_FEASIBILITY_V1', 'local': 'C31_B42_ATLAS_C2_V1', 'physics': 'C31_B42_ATLAS_C2_PHYSICS_V1'}
EXPECTED = {Path('/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/results/analysis/C31_B42_C2_N042_FINAL_3SEEDS_V1/FINAL_BASELINE_MANIFEST.json'): '1382d94e6f42c483da2655f907effeedba39de168841ff77582f2011122ad0f3', Path('/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/assets/anchors/C31_B42/C31_B42_C2_N_ABLATION_FINE_V1/ABLATION_MANIFEST.json'): '3ccf71e046b7d9113ea50ed3548867be45157d4466d1476985989d39d2a26885', Path('/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/results/learning/global_pinn/C31_B_C2_N_ABLATION_FINE_PREPARATION_V1/PREPARATION_MANIFEST.json'): '10e0f9c3d29887feb3f058e0080244c8cb7791684216a36efea9d252745a6e69', Path('/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/code/scripts/learning/c31_b42_c2_full_seed_pipeline_v1.py'): 'b9c801000f0d0e4d828a2b80041eacb0a4f323b6a4a23c3aa9678a054b3f3206', Path('/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/assets/anchors/C31_B42/C31_B42_C2_N_ABLATION_V1/GEOMETRY_SELECTION.json'): '9c1b1581429e06ab210617e30614d12f1f63c25f512b70f55d9395adf537bf5f', Path('/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/results/analysis/C31_B_C2_N_ABLATION_SWEEP_FREEZE_V1/MANIFEST.json'): '7c15fcd501146fd1d6a9ecf8b4be5e8a0bf21ca1cd40c4e3645257c3c02b6f73'}
B34 = BASE / 'C26_B34_wcr08_v1_train/B_N034_seed34567_steps10000/checkpoint.pt'
B34_SHA = 'b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509'
COUNT_KEYS = ('train_spectral', 'train_modal', 'train_positive', 'train_joint', 'train_joint_positive')

def need(ok, msg):
    if not bool(ok):
        raise RuntimeError('N_ABLATION_STOP: ' + msg)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def write(p, d):
    with Path(p).open('x') as f:
        json.dump(d, f, indent=2, allow_nan=False)
        f.write('\n')

def rel(p):
    return str(Path(p).relative_to(ROOT))

def load(p, name):
    spec = importlib.util.spec_from_file_location(name, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

def run(p, *args):
    print('EXECUTE', p, *args, flush=True)
    subprocess.run([sys.executable, '-B', str(p), *map(str, args)], cwd=ROOT, check=True, env={**os.environ, 'PYTHONPATH': str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')})

def expr(s):
    return ast.parse(s, mode='eval').body

def assign(tree, name, value, scope=None):
    nodes = tree.body if scope is None else list(ast.walk(next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == scope))))
    hits = [n for n in nodes if isinstance(n, ast.Assign) and any((isinstance(t, ast.Name) and t.id == name for t in n.targets))]
    need(len(hits) == 1, f'assignment {name}: {len(hits)}')
    hits[0].value = expr(value)

def guard(tree, message, condition):
    hits = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and (n.func.id == 'need') and (len(n.args) >= 2) and isinstance(n.args[1], ast.Constant) and (n.args[1].value == message)]
    need(len(hits) == 1, f'guard {message}: {len(hits)}')
    hits[0].args[0] = expr(condition)

def replace_function(tree, name, source):
    hits = [i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef) and n.name == name]
    need(len(hits) == 1, 'function ' + name)
    tree.body[hits[0]] = ast.parse(source).body[0]

def path_expr(p):
    return f'Path({str(p)!r})'

def config(N):
    for p, h in EXPECTED.items():
        need(sha(p) == h, 'frozen source changed ' + str(p))
    prep = read(PREP / 'PREPARATION_MANIFEST.json')
    am = read(DATA / 'ABLATION_MANIFEST.json')
    d = DATA / f'N{N:03d}'
    mp = d / 'SUBSET_MANIFEST.json'
    m = read(mp)
    need(sha(mp) == am['subset_releases'][str(N)]['sha256'], 'subset manifest changed')
    need(m['n_unique_anchors'] == m['n_modal_anchors'] == m['n_spectral_anchors'] == N and m['n_spectral_only_anchors'] == 0, 'invalid paired budget')
    need(m['historical_model_weights_allowed'] is False and m['selection_uses_REF2000'] is False, 'invalid subset provenance')
    for name, h in m['artifact_sha256'].items():
        need(sha(d / name) == h, 'subset changed ' + name)
    templates = {}
    for stage, name in NAMES.items():
        p = PREP / f'N{N:03d}' / name
        rec = prep['templates'][str(N)][stage]
        need(sha(p) == rec['sha256'], 'template changed ' + name)
        templates[stage] = p
    support = PREP / 'C26_B_PHYSICS_COORDINATES_ONLY.csv'
    need(sha(support) == prep['pretraining_physics_sha256'], 'pretraining support changed')
    with np.load(d / 'ATLAS_PARTITION.npz', allow_pickle=False) as z:
        part = {k: z[k].copy() for k in z.files}
    gids = part['global_index']
    masks = [part[f'anchor_mask_{e}'] for e in (0, 1)]
    local = [int(x.sum()) for x in masks]
    shared = gids[masks[0] & masks[1]].tolist()
    npre = m['pretrain_budget']
    need(len(gids) == N and len(set(gids)) == N and (gids.tolist() == m['anchor_gids']), 'wrong TRAIN IDs')
    need(set(m['pretrain_gids']).issubset(gids) and len(set(m['pretrain_gids'])) == npre, 'wrong pretrain subset')
    need(local == [m['counts']['local0'], m['counts']['local1']] and len(shared) == m['counts']['shared'] and (sum(local) - len(shared) == N), 'wrong atlas masks')
    need(part['physics_xy'].shape == (4201, 2), 'physics geometry changed')
    return dict(N=N, npre=npre, d=d, m=m, templates=templates, support=support, part=part, local=local, shared=shared, budget=dict(spectral=N, modal=N, unique_coordinates=N, spectral_only=0))

def render(stage, c, work, seed, **kw):
    """Only runtime bindings and historical replay constants are changed."""
    tree = ast.parse(c['templates'][stage].read_text())
    scripts = work / 'scripts'
    names = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    mapping = {f'code/scripts/learning/{name}': rel(scripts / name) for name in NAMES.values()}
    mapping.update({f'results/learning/global_pinn/{name}': rel(work / name) for name in CAMPAIGNS.values()})

    class Paths(ast.NodeTransformer):

        def visit_Constant(self, n):
            if isinstance(n.value, str):
                for a, b in mapping.items():
                    n.value = n.value.replace(a, b)
            return n
    tree = Paths().visit(tree)
    assign(tree, 'ROOT', path_expr(ROOT))
    if 'BASE' in names:
        assign(tree, 'BASE', path_expr(work))
    if 'SEED' in names:
        assign(tree, 'SEED', repr(seed))
    if stage == 'pretrain':
        for name, p in [('SPECTRUM', c['support']), ('ANCHOR_DIR', c['d']), ('OUTROOT', work / '01_PRETRAIN')]:
            assign(tree, name, path_expr(p))
    elif stage == 'strict':
        assign(tree, 'DATA', path_expr(work / 'paired_input'))
        assign(tree, 'DATA_SHA', repr(kw['data_sha']))
        assign(tree, 'PARENT_SHA', repr(kw['parent_sha']))
        assign(tree, 'expected', repr(kw['replay']), scope='main')
    elif stage == 'sup':
        assign(tree, 'expected', repr(kw['replay']), scope='main')
    elif stage == 'lbfgs':

        class Success(ast.NodeTransformer):
            count = 0

            def visit_Raise(self, n):
                if 'ALL42_ALREADY_FOUND:' in ast.unparse(n):
                    self.count += 1
                    return ast.parse('print("ALL_TRAIN_ALREADY_FOUND_CONTINUE", flush=True)').body[0]
                return n
        patch = Success()
        tree = patch.visit(tree)
        need(patch.count == 1, 'ALL42 guard missing')
    elif stage == 'feas':
        assign(tree, 'PARENTS', repr(kw['parents']))
    elif stage == 'local':
        assign(tree, 'GEOMETRY_SHA', repr(kw['geometry_sha']))
        assign(tree, 'PARENT_SHA', repr(kw['global_sha']))
        guard(tree, 'shared anchors changed', f"sorted(gids[a0 & a1].tolist()) == sorted({c['shared']!r})")
        assign(tree, 'expected_initial', f"{kw['local_replay']!r}[e]['train_joint_positive']", scope='main')
        guard(tree, 'local parent mode/positivity mismatch', f"initial['train_modal'] == {kw['local_replay']!r}[e]['train_modal'] and initial['train_positive'] == {kw['local_replay']!r}[e]['train_positive']")
    elif stage == 'physics':
        assign(tree, 'PARENT_FILES', repr(tuple((r['checkpoint'] for r in kw['local_parents']))))
        assign(tree, 'PARENT_SHA', repr(tuple((r['checkpoint_sha256'] for r in kw['local_parents']))))
        replay = kw['physics_replay']
        guard(tree, 'local parent replay mismatch', f"initial['routed_negative'] == {replay['routed_negative']} and initial['overlap_sign_disagreement'] == {replay['overlap_sign_disagreement']} and [r['train_joint_positive'] for r in initial['local']] == {c['local']!r}")
    elif stage == 'ref':
        source = f"def load_historical_b34():\n    p = Path({str(B34)!r})\n    need(sha(p) == {B34_SHA!r}, 'historical comparator checkpoint changed')\n    state = torch.load(p, map_location='cpu', weights_only=False)\n    need(state['branch']=='B' and state['budget']==34 and state['config']==J.CFG, 'historical comparator metadata changed')\n    model=J.GlobalKHPINN(branch='B', **J.CFG).to(device=device, dtype=J.DTYPE)\n    model.load_state_dict(state['model'], strict=True)\n    return model\n"
        hits = [i for i, n in enumerate(tree.body) if isinstance(n, ast.Assign) and any((isinstance(t, ast.Name) and t.id == 'b34' for t in n.targets))]
        need(len(hits) == 1, 'missing historical comparator')
        assign(tree, 'b34', 'load_historical_b34()')
        tree.body.insert(hits[0], ast.parse(source).body[0])
        guard(tree, 'V57 checkpoint is not B34', f"old['checkpoint_sha256'] == {B34_SHA!r}")
        for n in ast.walk(tree):
            if isinstance(n, ast.Dict):
                for k, v in zip(n.keys, n.values):
                    if isinstance(k, ast.Constant) and k.value in ('target_99pct_pass', 'target_99pct_positive_pass'):
                        need(isinstance(v, ast.Compare) and ast.unparse(v.comparators[0]) == '1980', 'threshold changed')
                        v.comparators[0] = ast.Constant(1981)
    elif stage == 'modal':
        assign(tree, 'RUN', path_expr(work / '08_MODAL'))
        assign(tree, 'EXPECTED_PARENT', repr({seed: kw['selected_sha']}))
        replace_function(tree, 'paths', f"def paths(seed):\n    need(seed == {seed}, 'wrong seed')\n    base=Path({str(work)!r})\n    source=base/'scripts'\n    evaluator=source/{NAMES['ref']!r}\n    selection_path=base/'07_LOCK'/'CANDIDATE_SELECTION.json'\n    s=read(selection_path)\n    need(s['selection_uses_reference_test_labels'] is False, 'bad selection provenance')\n    cp=ROOT/s['checkpoint']\n    need(cp.is_relative_to(base), 'external atlas parent')\n    need(sha(cp)==s['checkpoint_sha256']==EXPECTED_PARENT[seed], 'wrong modal refinement parent')\n    mp=ROOT/s['physics_manifest']\n    need(mp.is_relative_to(base) and sha(mp)==s['physics_manifest_sha256'], 'wrong physics manifest')\n    pm=read(mp)\n    need(pm['status']=='PHYSICS_PILOT_COMPLETE' and pm['supervision']==BUDGET, 'wrong parent supervision')\n    need(pm['validation_labels_used'] is False and pm['reference_test_labels_used'] is False, 'forbidden supervision')\n    for p,digest in pm['source_sha256'].items(): need(sha(ROOT/p)==digest, 'physics source changed')\n    return base,source,evaluator,selection_path,s,cp,mp\n")
        main = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main'))
        hits = [i for i, n in enumerate(main.body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and (len(n.value.args) >= 2) and isinstance(n.value.args[1], ast.Constant) and (n.value.args[1].value == 'no admissible candidate')]
        need(len(hits) == 1, 'modal candidate gate missing')
        main.body[hits[0]] = ast.parse("if not candidates:\n    write(out/'NO_ADMISSIBLE_CANDIDATE.json', {'status':'NO_ADMISSIBLE_MODAL_CANDIDATE','seed':seed,'supervision':BUDGET,'history':history,'reference_evaluated':False})\n    print('NO_ADMISSIBLE_MODAL_CANDIDATE',seed,flush=True)\n    return").body[0]
    ast.fix_missing_locations(tree)
    text = ast.unparse(tree) + '\n'
    compile(text, str(scripts / NAMES[stage]), 'exec')
    return text

def emit(stage, c, work, seed, **kw):
    p = work / 'scripts' / NAMES[stage]
    text = render(stage, c, work, seed, **kw)
    with p.open('x') as f:
        f.write(text)
    print('BOUND_SOURCE', stage, sha(p), flush=True)
    return p

def check_pretrain(c, work, seed):
    """Use original modal loader on the reduced IDs, then verify paired release."""
    p = work / 'scripts' / NAMES['pretrain']
    t = render('pretrain', c, work, seed)
    m = types.ModuleType('c26_precheck')
    m.__file__ = str(p)
    exec(compile(t, str(p), 'exec'), m.__dict__)
    a, y, P = m.load_anchors('B', c['npre'])
    ids = a.global_index.to_numpy()
    need(len(ids) == len(set(ids)) == c['npre'] and set(ids) == set(c['m']['pretrain_gids']), 'pretrain IDs changed')
    with np.load(c['d'] / f"TRAIN_B_{c['N']}_MODES.npz", allow_pickle=False) as z:
        gids = z['global_index']
        idx = np.array([{int(g): i for i, g in enumerate(gids)}[int(g)] for g in ids])
        yy = z['y']
        positive = yy >= 0
        need(np.allclose(a[['Mach', 'alpha']].to_numpy(), np.column_stack([z['Mach'], z['alpha']])[idx], rtol=0, atol=1e-12), 'pretrain coordinates changed')
        need(np.allclose(a.cr_ref.to_numpy() + 1j * a.ci_ref.to_numpy(), (z['cr'] + 1j * z['ci'])[idx], rtol=0, atol=1e-12), 'pretrain spectrum changed')
        q = (z['p_real'] + 1j * z['p_imag'])[idx][:, positive]
        need(np.allclose(y, yy[positive], rtol=0, atol=1e-10) and P.shape == q.shape, 'pretrain modal grid changed')
        need(np.max(np.linalg.norm(P - q, axis=1) / np.linalg.norm(q, axis=1)) < 1e-08, 'pretrain modal labels changed')
    support = pd.read_csv(c['support'])
    need(list(support.columns) == ['branch', 'Mach', 'alpha'] and len(support) == 5403 and (support.branch == 'B').all(), 'invalid physics-only support')
    print('PAIRED_PRETRAIN_REPLAY_PASS', c['N'], c['npre'], flush=True)

def static_check(c, work, seed):
    zero = {k: 0 for k in COUNT_KEYS}
    fake = {'data_sha': '0' * 64, 'parent_sha': '0' * 64, 'replay': zero, 'parents': {'FROM_STANDARD': ('LBFGS_STANDARD', 1), 'FROM_THRESHOLD': ('LBFGS_THRESHOLD', 1)}, 'geometry_sha': '0' * 64, 'global_sha': '0' * 64, 'local_replay': [zero, zero], 'local_parents': [{'checkpoint': 'checkpoint_outer001.pt', 'checkpoint_sha256': '0' * 64}] * 2, 'physics_replay': {'routed_negative': 0, 'overlap_sign_disagreement': 0}, 'selected_sha': '0' * 64}
    for stage in NAMES:
        render(stage, c, work, seed, **fake)
    print('ALL_BINDINGS_COMPILE_PASS', c['N'], seed, flush=True)

def prepare():
    need(not RUN.exists(), 'campaign exists')
    for d in (FREEZE, DATA, PREP):
        subprocess.run(['sha256sum', '-c', '--quiet', str(d / 'SOURCES.sha256')], cwd=ROOT, check=True)
    src = pd.read_csv(ROOT / 'classical_ref/spectral/C11/reference_jet_all_full.csv', usecols=['branch', 'Mach', 'alpha'], low_memory=False)
    src = src.loc[src.branch == 'B', ['branch', 'Mach', 'alpha']].reset_index(drop=True)
    copy = pd.read_csv(PREP / 'C26_B_PHYSICS_COORDINATES_ONLY.csv')
    need(list(src.columns) == list(copy.columns) and np.array_equal(src.branch.to_numpy(), copy.branch.to_numpy()) and np.allclose(src[['Mach', 'alpha']], copy[['Mach', 'alpha']], rtol=0, atol=1e-15), 'pretraining physics support/order changed')
    for N in BUDGETS:
        c = config(N)
        check_pretrain(c, RUN / f'N{N:03d}' / f'seed{SEEDS[0]}', SEEDS[0])
        for seed in SEEDS:
            static_check(c, RUN / f'N{N:03d}' / f'seed{seed}', seed)
    RUN.mkdir(parents=True, exist_ok=False)
    write(RUN / 'PROTOCOL_MANIFEST.json', {'status': 'PREFLIGHT_PASS_NOT_TRAINED', 'budgets': list(BUDGETS), 'seeds': list(SEEDS), 'pipeline_sha256': sha(__file__), 'inputs_sha256': {rel(p): h for p, h in EXPECTED.items()}, 'strict_min_count': 1981, 'max_concurrent_array_tasks': 5, 'initialization': 'FROM_SCRATCH', 'historical_checkpoint_training_allowed': False, 'ref2000_selection_allowed': False, 'relative_physics_eliminatory_for_budget': False, 'new_classical_calculations': 0, 'shared_runtime_sources_sha256': {rel(p): sha(p) for p in (ROOT / 'code/models/global_kh_pinn.py', ROOT / 'assets/configs/global_pinn/C13D_PILOT_WEIGHTS.json')}})
    print('N_ABLATION_STATIC_PREFLIGHT_PASS', flush=True)

def main_run(N, seed):
    protocol = read(RUN / 'PROTOCOL_MANIFEST.json')
    need(protocol['pipeline_sha256'] == sha(__file__), 'pipeline changed after preflight')
    for name, digest in protocol['shared_runtime_sources_sha256'].items():
        need(sha(ROOT / name) == digest, 'runtime source changed ' + name)
    c = config(N)
    budget = c['budget']
    part = c['part']
    m = c['m']
    npre = c['npre']
    local = c['local']
    work = RUN / f'N{N:03d}' / f'seed{seed}'
    need(torch.cuda.is_available(), 'CUDA unavailable')
    need(not work.exists(), 'realization already exists')
    work.mkdir(parents=True, exist_ok=False)
    (work / 'scripts').mkdir()
    F = load(OLD, 'historical_pipeline_helpers')
    F.BUDGET = budget
    device = torch.device('cuda')
    torch.set_num_threads(1)

    def scientific_stop(reason, **details):
        write(work / 'PIPELINE_MANIFEST.json', dict(status='SCIENTIFIC_GATE_FAILED', reason=reason, N=N, seed=seed, budget=budget, reference_evaluated=False, **details))
        print('SCIENTIFIC_GATE_FAILED', N, seed, reason, flush=True)
    check_pretrain(c, work, seed)
    p = emit('pretrain', c, work, seed)
    run(p, '--branch', 'B', '--budget', npre, '--steps', 10000, '--seed', seed)
    pre = work / '01_PRETRAIN' / f'B_N{npre:03d}_seed{seed}_steps10000'
    parent = pre / 'checkpoint.pt'
    ps = sha(parent)
    ck = torch.load(parent, map_location='cpu', weights_only=False)
    status = read(pre / 'status.json')
    need(status['status'] == 'PASS' and status['completed_steps'] == 10000 and (ck['branch'] == 'B') and (ck['budget'] == npre) and (ck['steps'] == 10000) and (ck['seed'] == seed), 'invalid pretrain')
    need(all((torch.isfinite(v).all().item() for v in ck['model'].values())), 'nonfinite pretrain')
    del ck
    write(pre / 'PRETRAIN_MANIFEST.json', dict(initialization='FROM_SCRATCH', parent_checkpoint=None, seed=seed, budget=npre, anchor_gids=m['pretrain_gids'], checkpoint_sha256=ps, spectral_only_anchors=0))
    print('STAGE_01_COMPLETE', N, seed, ps, flush=True)
    inp = work / 'paired_input'
    inp.mkdir()
    names = [f'TRAIN_B_{N}.csv', f'TRAIN_B_{N}_MODES.npz']
    for name in names:
        shutil.copy2(c['d'] / name, inp / name)
        need(sha(inp / name) == m['artifact_sha256'][name], 'paired copy mismatch')
    dm = dict(m)
    dm.update(parent_checkpoint=rel(parent), parent_checkpoint_sha256=ps, artifact_sha256={name: sha(inp / name) for name in names}, subset_manifest_sha256=sha(c['d'] / 'SUBSET_MANIFEST.json'))
    write(inp / 'MANIFEST.json', dm)
    ds = sha(inp / 'MANIFEST.json')
    joint = work / CAMPAIGNS['strict']
    ji = joint / 'inputs'
    ji.mkdir(parents=True)
    orig = BASE / CAMPAIGNS['strict'] / 'inputs'
    shutil.copy2(orig / 'PHYS_COORDS.csv', ji / 'PHYS_COORDS.csv')
    pm = read(orig / 'PHYS_MANIFEST.json')
    need(sha(ji / 'PHYS_COORDS.csv') == pm['coordinate_sha256'] == m['physics_coordinate_sha256'], 'physics copy mismatch')
    pm['paired_release_manifest_sha256'] = ds
    write(ji / 'PHYS_MANIFEST.json', pm)
    kw = dict(data_sha=ds, parent_sha=ps, replay={k: 0 for k in COUNT_KEYS})
    src = render('strict', c, work, seed, **kw)
    J = types.ModuleType('strict_precheck')
    J.__file__ = str(work / 'scripts' / NAMES['strict'])
    exec(compile(src, J.__file__, 'exec'), J.__dict__)
    A, C, P, y, gids, X, original = J.load_inputs()
    need(original == parent and np.array_equal(A, part['anchor_xy']) and np.array_equal(gids, part['global_index']) and np.array_equal(X, part['physics_xy']), 'data/atlas binding mismatch')
    model = J.make_model(parent, device)
    q, yy = J.sample_physics(X, np.random.default_rng(20261125))
    audit, _ = J.audit(model, A, C, P, y, gids, X, q, yy, device)
    del model
    torch.cuda.empty_cache()
    kw['replay'] = {k: audit[k] for k in COUNT_KEYS}
    strict = emit('strict', c, work, seed, **kw)
    J = load(strict, 'reduced_strict')
    for variant in ('W_B34', 'W_A42'):
        run(strict, '--variant', variant, '--steps', 2000)
        mm, _ = F.history(joint / f'{variant}_steps2000', 'TRAIN_COMPLETED_NOT_FROZEN')
        need(mm['supervision'] == budget and mm['parent_sha256'] == ps, 'joint provenance changed')
    print('STAGE_02_COMPLETE', N, seed, flush=True)
    sup = emit('sup', c, work, seed, **kw)
    for variant in ('SUP_STANDARD', 'SUP_BALANCED_CI'):
        run(sup, '--variant', variant, '--steps', 4000)
        F.best(work / CAMPAIGNS['sup'] / f'{variant}_steps4000', 'SUPERVISED_DIAGNOSTIC_COMPLETE', F.train_rank)
    print('STAGE_03_COMPLETE', N, seed, flush=True)
    lb = emit('lbfgs', c, work, seed)
    parents = {}
    for variant, key in [('LBFGS_STANDARD', 'FROM_STANDARD'), ('LBFGS_THRESHOLD', 'FROM_THRESHOLD')]:
        run(lb, '--variant', variant)
        r = F.best(work / CAMPAIGNS['lbfgs'] / variant, 'LBFGS_DIAGNOSTIC_COMPLETE', F.train_rank)
        parents[key] = (variant, int(r['outer']))
    print('STAGE_04_COMPLETE', N, seed, flush=True)
    feas = emit('feas', c, work, seed, parents=parents)
    for v in ('FROM_STANDARD', 'FROM_THRESHOLD'):
        run(feas, '--variant', v)
        F.best(work / CAMPAIGNS['feas'] / v, 'FEASIBILITY_COMPLETE', F.feasibility_rank)
    fd = work / CAMPAIGNS['feas'] / 'FROM_THRESHOLD'
    winner = F.best(fd, 'FEASIBILITY_COMPLETE', F.feasibility_rank)
    gp = fd / winner['checkpoint']
    gs = sha(gp)
    print('STAGE_05_COMPLETE', N, seed, flush=True)
    lr = work / CAMPAIGNS['local']
    ai = lr / 'inputs'
    ai.mkdir(parents=True)
    shutil.copy2(c['d'] / 'ATLAS_PARTITION.npz', ai / 'ATLAS_PARTITION.npz')
    need(sha(ai / 'ATLAS_PARTITION.npz') == m['artifact_sha256']['ATLAS_PARTITION.npz'], 'atlas copy mismatch')
    assignment = pd.DataFrame(dict(global_index=gids, Mach=A[:, 0], alpha=A[:, 1], owner=part['anchor_owner'], expert0=part['anchor_mask_0'].astype(int), expert1=part['anchor_mask_1'].astype(int)))
    assignment.to_csv(ai / 'ANCHOR_ASSIGNMENT.csv', index=False, mode='x')
    gm = {'status': 'GEOMETRY_FROZEN_NOT_TRAINED', 'branch': 'B', 'n_experts': 2, 'unique_spectral_anchors': N, 'unique_modal_anchors': N, 'spectral_only_anchors': 0, 'parent_checkpoint': rel(gp), 'parent_checkpoint_sha256': gs, 'parent_manifest_sha256': sha(fd / 'RUN_MANIFEST.json'), 'original_B34_sha256': ps, 'paired_release_sha256': ds, 'physics_coordinate_sha256': sha(ji / 'PHYS_COORDS.csv'), 'strict_loader_sha256': sha(strict), 'selected_partition': {'cut': 0.1, 'overlap_min': 0.06666666666666667, 'overlap_max': 0.15000000000000002, 'local_anchors': local, 'owned_anchors': [int((part['anchor_owner'] == e).sum()) for e in (0, 1)], 'shared_anchors': len(c['shared']), 'shared_gids': c['shared'], 'unique_union': N}, 'test_labels_used': False, 'geometry_source_sha256': sha(c['d'] / 'SUBSET_MANIFEST.json'), 'artifacts': {name: sha(ai / name) for name in ('ATLAS_PARTITION.npz', 'ANCHOR_ASSIGNMENT.csv')}}
    write(ai / 'ATLAS_MANIFEST.json', gm)
    geom = sha(ai / 'ATLAS_MANIFEST.json')
    model = J.make_model(parent, device)
    ck = torch.load(gp, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    del ck
    replays = []
    for e in (0, 1):
        mask = part[f'anchor_mask_{e}']
        xm = part[f'physics_mask_{e}']
        q, yy = J.sample_physics(X[xm], np.random.default_rng(20261125 + e))
        r, _ = J.audit(model, A[mask], C[mask], P[mask], y, gids[mask], X[xm], q, yy, device)
        replays.append({k: r[k] for k in COUNT_KEYS})
    del model
    torch.cuda.empty_cache()
    ls = emit('local', c, work, seed, geometry_sha=geom, global_sha=gs, local_replay=replays)
    local_parents = []
    for e, n in enumerate(local):
        run(ls, '--expert', e)
        lm, h = F.history(lr / f'EXPERT_{e}', 'LOCAL_SPECIALIZATION_COMPLETE')
        need(lm['local_spectral_anchors'] == lm['local_modal_anchors'] == n and lm['spectral_only_anchors'] == 0 and (lm['original_B34_sha256'] == ps), 'local provenance changed')
        local_parents.append(lm['best'])
    if not all((r['margin_pass'] for r in local_parents)):
        return scientific_stop('LOCAL_MARGIN_GATE_FAILED', local_best=local_parents)
    print('STAGE_06_COMPLETE', N, seed, flush=True)
    ci = []
    for e, r in enumerate(local_parents):
        model = J.make_model(parent, device)
        ck = torch.load(lr / f'EXPERT_{e}' / r['checkpoint'], map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'], strict=True)
        with torch.no_grad():
            values = []
            for i in range(0, len(X), 512):
                q = X[i:i + 512]
                _, v = model.eigenvalue(J.T(q[:, 0:1], device), J.T(q[:, 1:2], device))
                values.extend(v.cpu().numpy().reshape(-1))
            ci.append(np.array(values))
        del model, ck
    overlap = part['physics_mask_0'] & part['physics_mask_1']
    routed = np.where(part['physics_owner'] == 0, ci[0], ci[1])
    replay = dict(routed_negative=int((routed < 0).sum()), overlap_sign_disagreement=int(((ci[0][overlap] > 0) != (ci[1][overlap] > 0)).sum()))
    torch.cuda.empty_cache()
    phy = emit('physics', c, work, seed, local_parents=local_parents, physics_replay=replay)
    run(phy)
    pdirectory = work / CAMPAIGNS['physics'] / 'joint'
    pm, h = F.history(pdirectory, 'PHYSICS_PILOT_COMPLETE')
    need(pm['supervision'] == budget and pm['original_B34_sha256'] == ps and (pm['reference_test_labels_used'] is False) and (pm['validation_labels_used'] is False), 'physics provenance changed')
    eligible = [r for r in h if F.physics_eligible(r)]
    candidates = eligible or [r for r in h if r['accepted'] and r['all_local_pass']]
    if not candidates:
        return scientific_stop('NO_TRAIN_VALID_PHYSICS_CANDIDATE')
    best = min(candidates, key=F.physics_rank)
    cp = pdirectory / best['checkpoint']
    cs = sha(cp)
    need(cs == best['checkpoint_sha256'], 'selected physics checkpoint changed')
    lock = work / '07_LOCK'
    lock.mkdir()
    selection = {'status': 'CANDIDATE_LOCKED_BEFORE_REF2000', 'branch': 'B', 'seed': seed, 'budget': N, 'n_experts': 2, 'spectral_only_anchors': 0, 'selected_block': best['block'], 'routing_cut': 0.1, 'checkpoint': rel(cp), 'checkpoint_sha256': cs, 'physics_manifest': rel(pdirectory / 'RUN_MANIFEST.json'), 'physics_manifest_sha256': sha(pdirectory / 'RUN_MANIFEST.json'), 'geometry_sha256': geom, 'paired_release_sha256': ds, 'selection_audit': best, 'selection_uses_reference_test_labels': False, 'physics_gate_pass': bool(eligible), 'fallback_used': not bool(eligible), 'final_model_certified': False}
    write(lock / 'CANDIDATE_SELECTION.json', selection)
    print('STAGE_07_PHYSICS_LOCKED', N, seed, best['block'], flush=True)
    emit('ref', c, work, seed)
    modal = emit('modal', c, work, seed, selected_sha=cs)
    run(modal, '--seed', seed)
    md = work / '08_MODAL' / f'seed{seed}'
    if (md / 'NO_ADMISSIBLE_CANDIDATE.json').is_file():
        return scientific_stop('NO_ADMISSIBLE_MODAL_CANDIDATE', diagnostic=rel(md / 'NO_ADMISSIBLE_CANDIDATE.json'))
    final = read(md / 'FINAL_MANIFEST.json')
    mm, h = F.history(md, 'MODAL_REFINEMENT_COMPLETE')
    winner = mm['selected']
    cp = md / winner['checkpoint']
    sp = md / 'REF2000/RESULTS/RUN_SUMMARY.json'
    summary = read(sp)
    need(final['status'] == 'MODAL_REFINEMENT_REF2000_COMPLETE' and mm['supervision'] == summary['supervision'] == budget and (sha(cp) == final['selected_checkpoint_sha256'] == summary['checkpoint_sha256']) and (sha(sp) == final['reference_summary_sha256']), 'final provenance mismatch')
    old_state = torch.load(ROOT / selection['checkpoint'], map_location='cpu', weights_only=False)['models']
    new_state = torch.load(cp, map_location='cpu', weights_only=False)['models']
    for e in ('expert_0', 'expert_1'):
        need(set(old_state[e]) == set(new_state[e]), 'model tensor keys changed')
        for name in old_state[e]:
            if not name.startswith('mode_head.'):
                need(torch.equal(old_state[e][name], new_state[e][name]), 'frozen tensor changed ' + e + '/' + name)
    del old_state, new_state
    need(mm['spectral_parameters_frozen'] and mm['spectral_predictions_replayed'] and (mm['reference_test_labels_used'] is False) and (mm['validation_labels_used'] is False), 'invalid modal training')
    for name, digest in summary['artifacts_sha256'].items():
        need(sha(sp.parent / name) == digest, 'REF artifact changed')
    p = pd.read_csv(sp.parent / 'POINTWISE_B_2000.csv')
    need(np.array_equal(p.sample_id.to_numpy(), np.arange(2000, 4000)), 'REF IDs changed')
    joint = (p.spectral_error < 0.02) & (p.modal_error < 0.05) & (p.ci_pred > 0)
    count = int(joint.sum())
    need(np.array_equal(joint, p.joint_positive_pass) and count == final['joint_positive_count'] == summary['overall']['joint_positive_pass'], 'REF count mismatch')
    write(work / 'PIPELINE_MANIFEST.json', {'status': 'FULL_PIPELINE_COMPLETE', 'N': N, 'seed': seed, 'budget': budget, 'pretrain_budget': npre, 'initialization': 'FROM_SCRATCH', 'pretrain_checkpoint': rel(parent), 'pretrain_sha256': ps, 'selected_checkpoint': rel(cp), 'selected_checkpoint_sha256': sha(cp), 'selected_block': winner['block'], 'physics_gate_pass': winner['physics_gate_pass'], 'joint_positive_count': count, 'joint_positive_pct': count / 20.0, 'strict_99_pass': count >= 1981, 'reference_summary': rel(sp), 'reference_summary_sha256': sha(sp), 'historical_weights_used_for_training': False, 'reference_labels_used_for_training': False, 'historical_B34_loaded_only_in_final_evaluator': True, 'frozen_tensors_independently_verified': True, 'adapted_sources_sha256': {rel(p): sha(p) for p in sorted((work / 'scripts').glob('*.py'))}, 'subset_manifest_sha256': sha(c['d'] / 'SUBSET_MANIFEST.json')})
    print('FULL_N_ABLATION_COMPLETE', N, seed, count, '/2000', 'STRICT99', count >= 1981, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--N', type=int, choices=BUDGETS)
    ap.add_argument('--seed', type=int, choices=SEEDS)
    args = ap.parse_args()
    if args.preflight:
        prepare()
        return
    need(args.N is not None and args.seed is not None, 'N and seed required')
    main_run(args.N, args.seed)
if __name__ == '__main__':
    main()
