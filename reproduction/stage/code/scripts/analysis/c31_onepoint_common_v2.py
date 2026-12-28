"""C31-V2: immutable A42 + selected projected B34, CPU-only one-point pilot."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTROOT = ROOT / 'results/analysis/C31_onepoint_B34_projected_v2'
A_FREEZE = ROOT / 'results/learning/global_pinn/C15_B08_15_campaign/C30J42_FINAL_A_ANCHOR_BUDGET.json'
B_FREEZE = ROOT / 'results/learning/global_pinn/FINAL_AB_B_PROJECTION_V1/C26B_PROJECTED_OUTPUT_FREEZE_V1.json'
A_SHA = 'd96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa'
B_SHA = 'b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509'
B_PROJECTION_SHA = '24ae93a5e561e1a03876005189170f07070da27f45481983617c6381f36d338f'
A_CK = ROOT / 'results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt'
B_CK = ROOT / 'results/learning/global_pinn/C26_B34_wcr08_v1_train/B_N034_seed34567_steps10000/checkpoint.pt'
B_PROJECTION_MODULE = ROOT / 'code/models/kh_growth_output_projection_v1.py'
C11_INDEX = ROOT / 'assets/manifests/classical_global_v1/C11_MODAL_PRODUCTION_INDEX.csv'
C11_MODES = ROOT / 'classical_ref/modal/C11/slices'
MACH = 0.6
ALPHA = 0.65
BRANCH_PARITY = {'A': 'odd', 'B': 'even'}


def require(flag, msg):
    if not bool(flag):
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def dump_new(path, obj):
    def convert(obj):
        if isinstance(obj, np.generic): return obj.item()
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, Path): return str(obj)
        raise TypeError(f'Unserializable {type(obj)}')
    payload = json.dumps(obj, indent=2, allow_nan=False, default=convert) + '\n'
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        f.write(payload)


def checkpoint_path(branch, seed=None):
    if branch == 'A':
        require(seed in (None, 12345), 'Only A42 seed 12345 is frozen')
        return A_CK
    if branch == 'B':
        require(seed in (None, 34567), 'Selected final B34 uses seed 34567')
        return B_CK
    raise RuntimeError('Unknown branch '+str(branch))


def preflight(branch):
    import pandas as pd
    require(branch in BRANCH_PARITY, 'Unknown branch')
    require(A_FREEZE.is_file() and B_FREEZE.is_file(), 'Missing official freeze manifest')
    a,b = json.loads(A_FREEZE.read_text()), json.loads(B_FREEZE.read_text())
    require(a.get('configuration') == 'A42' and a.get('status') == 'FROZEN', 'A42 central manifest not frozen')
    require(a.get('checkpoint_sha256') == A_SHA, 'A42 manifest SHA discrepancy')
    require(b.get('status') == 'FROZEN' and b.get('selected_seed') == 34567
            and b.get('steps') == 10000 and b.get('anchors') == 34, 'B34 freeze inconsistent')
    require(b.get('checkpoint') == B_CK.relative_to(ROOT).as_posix(), 'Official B34 checkpoint mismatch')
    require(b.get('checkpoint_sha256') == B_SHA, 'B34 manifest SHA discrepancy')
    require(b.get('projection') == 'ci_final = max(0, ci_raw)' and
            b.get('cr_transformation') == 'identity' and
            b.get('model_weights_modified') is False,
            'B34 projection semantics differ from approved projection')
    require(b.get('modes_recomputed_after_projection') is False and
            b.get('pde_residual_revalidated_after_projection') is False,
            'Unexpected official modal/PDE projection policy')
    require(b.get('projection_module') == B_PROJECTION_MODULE.relative_to(ROOT).as_posix(),
            'Unexpected B34 projection module path')
    require(b.get('projection_module_sha256') == B_PROJECTION_SHA, 'Projection module SHA mismatch in freeze')
    for key,p,expected in [('A42',A_CK,A_SHA),('B34',B_CK,B_SHA),('B projection',B_PROJECTION_MODULE,B_PROJECTION_SHA)]:
        require(p.is_file(), f'Missing {key}: {p}')
        require(sha(p)==expected, f'{key} hash changed: {p}')
    require(C11_INDEX.is_file(), 'C11 reference index absent')
    d = pd.read_csv(C11_INDEX)
    for br in ('A','B'):
        q=d[(d.branch==br)&((d.Mach-MACH).abs()<1e-10)&((d.alpha-ALPHA).abs()<1e-10)]
        require(len(q)==1, f'Expected exactly one C11 reference for {br} at {(MACH,ALPHA)}: {len(q)}')
        require((C11_MODES / str(q.iloc[0].slice_file)).is_file(), f'Missing {br} C11 modal slice')
    for x in ['code/src/classical_solver/riccati_shooting.py',
              'code/src/classical_solver/modal_reconstruction.py',
              'code/scripts/classical/c11a_produce_pressure_modes.py',
              'code/scripts/classical/c30j42_solve_and_reconstruct_v1.py',
              'code/models/global_kh_pinn.py',
              'code/models/global_kh_pinn_A_corefactor_spectral_v1.py']:
        require((ROOT/x).is_file(), f'Missing source {x}')
    ck=checkpoint_path(branch)
    return {
        'branch':branch, 'seed':12345 if branch=='A' else 34567,
        'Mach':MACH, 'alpha':ALPHA, 'checkpoint_path':str(ck.relative_to(ROOT)),
        'checkpoint_sha256':sha(ck), 'a42_checkpoint_sha256':A_SHA,
        'b34_checkpoint_sha256':B_SHA, 'b34_projection_module_sha256':B_PROJECTION_SHA,
        'parity':BRANCH_PARITY[branch],
        'output_convention':'ci_raw' if branch=='A' else 'ci_final=max(0,ci_raw); mode unchanged',
        'reference_type':'C11 reference only for scoring, never timed seeds',
        'device':'cpu', 'dtype':'float64', 'torch_num_threads':1
    }
