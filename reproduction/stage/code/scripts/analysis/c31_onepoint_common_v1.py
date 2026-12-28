"""C31 one-point benchmark: fixed inputs, immutable sources, safe JSON exports."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTROOT = ROOT / 'results/analysis/C31_onepoint_v1'
FREEZEDIR = ROOT / 'results/learning/global_pinn/C15_B08_15_campaign'
B_FREEZE = FREEZEDIR / 'C15_FINAL_B_ANCHOR_BUDGET.json'
A_FREEZE = FREEZEDIR / 'C30J42_FINAL_A_ANCHOR_BUDGET.json'
A_SHA = 'd96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa'
B_FREEZE_SHA = 'f844744385e77f4cce5f42cbcd62d7e3299c541ccf69cee49d0abeb89ed48a6d'
A_CK = ROOT / 'results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt'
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


def checkpoint_path(branch, seed=12345):
    if branch == 'A':
        require(seed == 12345, 'A42 frozen seed is 12345')
        return A_CK
    require(branch == 'B' and seed in (12345, 23456, 34567), 'Wrong B9 seed')
    return ROOT / f'results/learning/global_pinn/C15a/B_N009_seed{seed}_steps10000/checkpoint.pt'


def preflight(branch, seed=12345):
    import pandas as pd
    require(branch in BRANCH_PARITY, 'Unknown branch')
    require(A_FREEZE.is_file() and B_FREEZE.is_file(), 'Missing frozen manifests')
    a, b = json.loads(A_FREEZE.read_text()), json.loads(B_FREEZE.read_text())
    require(a.get('configuration') == 'A42' and a.get('status') == 'FROZEN', 'A42 not frozen')
    require(b.get('branch') == 'B' and b.get('status') == 'FROZEN' and b.get('minimal_robust_anchor_budget') == 9, 'B9 not frozen')
    require(b.get('seeds') == [12345,23456,34567], 'Unexpected B9 seed ensemble')
    require(sha(B_FREEZE) == B_FREEZE_SHA, 'B9 freeze altered')
    require(A_CK.is_file() and sha(A_CK) == A_SHA, 'A42 checkpoint changed')
    ck = checkpoint_path(branch, seed)
    require(ck.is_file(), 'Missing branch checkpoint: '+str(ck))
    require(C11_INDEX.is_file(), 'C11 reference index absent')
    d = pd.read_csv(C11_INDEX)
    for br in ('A','B'):
        q = d[(d.branch == br) & ((d.Mach-MACH).abs()<1e-10) & ((d.alpha-ALPHA).abs()<1e-10)]
        require(len(q) == 1, f'Expected exactly one C11 reference for {br}, point ({MACH},{ALPHA}); got {len(q)}')
        require((C11_MODES/str(q.iloc[0].slice_file)).is_file(), f'Missing {br} C11 modal slice')
    for x in ['code/src/classical_solver/riccati_shooting.py', 'code/src/classical_solver/modal_reconstruction.py',
              'code/scripts/classical/c11a_produce_pressure_modes.py', 'code/models/global_kh_pinn.py',
              'code/models/global_kh_pinn_A_corefactor_spectral_v1.py']:
        require((ROOT/x).is_file(), 'Missing source '+x)
    return {'branch': branch, 'seed': seed, 'Mach': MACH, 'alpha': ALPHA,
            'checkpoint_path': str(ck.relative_to(ROOT)), 'checkpoint_sha256': sha(ck),
            'a42_checkpoint_sha256': A_SHA, 'b9_manifest_sha256': B_FREEZE_SHA,
            'parity': BRANCH_PARITY[branch], 'reference_type':'C11 held out of timed solver path',
            'device':'cpu', 'dtype':'float64', 'torch_num_threads':1}
