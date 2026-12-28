#!/usr/bin/env python3
"""C41 N50 seed12345: one-factor C36 trust-radius sensitivity (R=2 vs R=1).
Reuse the selected C35 state and frozen C41 B0. No new anchors, no shooting,
no REF2000 labels for fitting/selection. Preserve the C36 physical guards.
"""
import argparse
import ast
import copy
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import torch

NAME = 'C41_B50_B1_TRUST_RADIUS2_V1'
SEED = 12345
TAG = f'N050_seed{SEED}'
LE = Path('code/scripts/learning')
REPLAY = LE / 'c41_b50_robustness_replay_v1.py'
REPLAY_SHA = 'fb748a9ba5092a2ee8567f5db28f782ba8a38840eb43a5000e1910d7e994297c'
OLD = Path('results/learning/global_pinn/C41_B50_ROBUSTNESS_REPLAY_V1') / TAG
OLD_EVAL = Path('results/analysis/C41_B50_ROBUSTNESS_REPLAY_V1') / TAG
OUT = Path('results/learning/global_pinn') / NAME / TAG
RES = Path('results/analysis') / NAME / TAG


def require(ok, message):
    if not bool(ok):
        raise RuntimeError('C41_RADIUS2_STOP: ' + str(message))


def load_replay():
    import hashlib
    require(hashlib.sha256(REPLAY.read_bytes()).hexdigest() == REPLAY_SHA, 'replay source hash')
    spec = importlib.util.spec_from_file_location('c41_radius2_replay', REPLAY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def patched_fit(z, r):
    path = LE / r.SOURCES[36][0]
    require(r.sha(path) == r.SOURCES[36][1], 'C36 source hash')
    src = path.read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'fit_B1')
    original = ast.get_source_segment(src, node)
    replacements = [
        ('/normref)<=1.', '/normref)<=4.'),
        ('and update<=1.0', 'and update<=2.0'),
        ('float(.999-D.square().sum()/normref)', 'float(.999*4.-D.square().sum()/normref)'),
        ('hard_trust_radius=1.0', 'hard_trust_radius=2.0'),
    ]
    patched = original
    for a, b in replacements:
        require(patched.count(a) == 1, 'unexpected C36 source: ' + a)
        patched = patched.replace(a, b, 1)
    restored = patched
    for a, b in reversed(replacements):
        require(restored.count(b) == 1, 'ambiguous reverse patch: ' + b)
        restored = restored.replace(b, a, 1)
    require(restored == original, 'unintended optimizer changes')
    exec(compile(patched, str(path) + ':R2', 'exec'), z.__dict__)
    print('C36_RADIUS_ONLY_PATCH_PASS', replacements, flush=True)
    return patched, replacements


def same_state(a, b, skip_prefix=None):
    return set(a) == set(b) and all(torch.equal(v, b[k]) for k, v in a.items() if not (skip_prefix and k.startswith(skip_prefix)))


def key(v):
    # Exactly the original C36 candidate-selection key.
    return (v['owned_joint'], min(v['joint'], v['joint_ad']), v['spectral'],
            -max(v['ci_ratio_max'], v['complex_max']/.02), -v['holdout_ratio_max'])


def context(r):
    checked = {}
    r.verify(REPLAY, REPLAY_SHA, checked)
    r.register(Path(__file__).resolve().relative_to(Path.cwd()), checked)
    mb = r.audit(OLD/'B1', checked)
    for stage in (37, 39):
        r.audit(OLD/f'C{stage}'/'LINEAR', checked)
    mt = r.audit(OLD/'C41/LINEAR', checked)
    require(mb['status'] == 'C41_REPLAY_B1_COMPLETE' and mt['status'] == 'C41_B0_COMPLETE', 'parent status')
    for m in (mb, mt):
        require(m['seed'] == SEED and m['budget'] == r.BUDGET and not m['reference_test_labels_read'] and m['new_shooting'] == 0, 'parent contract')
    require(mt['b0_kind'] == 'LINEAR' and mt['new_refinement_guard'] and mt['all_physics_guards'], 'B0 must be admissible')
    oldrow = mb['stages'][1]['selected']
    require(oldrow['guard'] and oldrow['joint'] == 28 and oldrow['owned_joint'] == 24 and .99 <= oldrow['relative_weight_update'] <= 1., 'C36 selected parent replay')
    require(mt['stages'][1]['selected'] == oldrow, 'C41 B1 selection mismatch')
    cp = torch.load(OLD/'C41/LINEAR/CANDIDATE.pt', map_location='cpu', weights_only=False)
    cb = torch.load(OLD/'B1/CANDIDATE.pt', map_location='cpu', weights_only=False)
    c35 = torch.load(OLD/'B1/C35_SELECTED.pt', map_location='cpu', weights_only=False)
    require(cp['seed'] == cb['seed'] == c35['seed'] == SEED and cp['budget'] == cb['budget'] == r.BUDGET, 'parent checkpoint metadata')
    require(same_state(cp['models']['expert_1'], cb['models']['expert_1']), 'B1 state replay')
    z = r.stage_module(36, SEED, OLD)
    d, modes, xy, X, _, held, am, xm = r.geometry(z)
    model = copy.deepcopy(z.original[1])
    model.load_state_dict(c35['model'], strict=True)
    model.eval().requires_grad_(False)
    prefix = 'spectral_head.net.' + str(len(model.spectral_head.net)-1) + '.'
    require(same_state(model.state_dict(), cp['models']['expert_1'], prefix), 'C35/C36 nonlast parameters')
    require(same_state(model.state_dict(), z.original[1].state_dict(), prefix), 'historical nonlast parameters')
    Wref = z.last_matrix(z.original[1]); W0 = z.last_matrix(model)
    update = float(torch.linalg.vector_norm(W0-Wref)/torch.linalg.vector_norm(Wref))
    require(np.isclose(update, mb['c35_selected']['selected']['relative_weight_update'], rtol=0, atol=1e-10), 'C35 exact incumbent')
    patched, replacements = patched_fit(z, r)
    checked.update(z.checked)
    print('PARENT_AND_GEOMETRY_PASS', 'B1_local', int(am[1].sum()), 'B1_train', int((xm[1]&~held).sum()), 'B1_holdout', int((xm[1]&held).sum()), 'C35_update', update, flush=True)
    return checked, mb, mt, cp, z, d, modes, xy, X, held, am, xm, model, prefix, patched, replacements


def train(r):
    require(not OUT.exists(), 'training output exists')
    checked, mb, mt, cp, z, d, modes, xy, X, held, am, xm, model, prefix, patched, replacements = context(r)
    history = []
    st = z.fit_B1(model, d, modes, am[1], z.a.T(X[xm[1]&~held]), z.a.T(X[xm[1]&held]), history)
    require(st['hard_trust_radius'] == 2.0 and st['selected']['guard'], 'R2 solver guard')
    for scope in ('baseline_anchor','baseline_holdout'):
        current, previous = st[scope], mb['stages'][1][scope]
        require(current.keys() == previous.keys() and all(np.isclose(current[k],previous[k],rtol=1e-8,atol=1e-12) for k in current), 'historical physical baseline changed '+scope)
    oldrow = mb['stages'][1]['selected']
    # Nested candidate set: retain original R1 if R2 does not improve the original key.
    improved = key(st['selected']) > key(oldrow)
    selected = st['selected'] if improved else oldrow
    state = z.p.clone(model) if improved else cp['models']['expert_1']
    require(same_state(state, cp['models']['expert_1'], prefix), 'nonlast B1 weights changed')
    cpnew = copy.deepcopy(cp)
    cpnew['models']['expert_1'] = state
    require(same_state(cpnew['models']['expert_0'], cp['models']['expert_0']), 'B0 changed')
    # Reconstruct the original C41 architecture, including its selected B0 adapter.
    q = r.stage_module(41, SEED, OLD)
    d2, modes2, xy2, X2, _, held2, am2, xm2 = r.geometry(q)
    require(np.array_equal(xy, xy2) and np.array_equal(modes, modes2) and np.array_equal(X, X2) and np.array_equal(held, held2), 'C41 geometry replay')
    v0 = q.new_model('LINEAR'); v1 = copy.deepcopy(q.original[1])
    v0.load_state_dict(cpnew['models']['expert_0'], strict=True)
    v1.load_state_dict(cp['models']['expert_1'], strict=True)
    for v in (v0, v1): v.eval().requires_grad_(False)
    before = pd.concat([q.local_eval(v,d2,modes2,am2[e],'C2',e) for e,v in enumerate((v0,v1))],ignore_index=True)
    require(int(before.loc[before.routed,'joint_pass_fd4'].sum()) == mt['routed_joint_fd4'], 'original local replay')
    v1.load_state_dict(state, strict=True)
    local = pd.concat([q.local_eval(v,d2,modes2,am2[e],'C2',e) for e,v in enumerate((v0,v1))],ignore_index=True)
    require(np.array_equal(before.modal_pass_fd4,local.modal_pass_fd4), 'local modal gate changed')
    require(np.array_equal(before.loc[before.expert==0,'joint_pass_fd4'],local.loc[local.expert==0,'joint_pass_fd4']), 'B0 local success changed')
    routed = local.loc[local.routed]
    require(len(routed) == routed.anchor_id.nunique() == 50, 'routed budget')
    b1 = local.loc[local.expert==1]
    require(int(b1.joint_pass_fd4.sum()) == selected['joint'] and int(b1.loc[b1.routed,'joint_pass_fd4'].sum()) == selected['owned_joint'], 'selected candidate replay')
    checked.update(q.checked)
    for path, digest in checked.items(): require(r.sha(path) == digest, 'input changed: '+path)
    OUT.mkdir(parents=True, exist_ok=False)
    r.save(OUT/'HISTORY.csv', pd.DataFrame(history)); r.save(OUT/'LOCAL_FINAL.csv', local); r.save(OUT/'ROUTED_FINAL.csv', routed)
    with (OUT/'FIT_B1_RADIUS2.py').open('x') as f: f.write(patched+'\n')
    with (OUT/'CANDIDATE.pt').open('xb') as f: torch.save(cpnew, f)
    r.write(OUT/'B1_SELECTION.json', dict(radius=2.0,selected_from='R2' if improved else 'R1',old=oldrow,new_solver=st,selected=selected,patches=replacements,selection_uses_ref2000=False,holdout_used_for_guard_and_selection=True))
    # Retain the C41 evaluator's manifest schema, but explicitly identify the new variant.
    manifest=copy.deepcopy(mt)
    manifest.update(variant=NAME,initialization='FROZEN_C41_B0_AND_OWN_C35_B1_RADIUS2',parent=str(OLD/'C41/LINEAR'),hard_trust_radius=2.0,selected_radius=2.0 if improved else 1.0,selected_from='R2' if improved else 'R1',routed_joint_fd4=int(routed.joint_pass_fd4.sum()),routed_joint_ad=int(routed.joint_pass_ad.sum()),all_physics_guards=bool(mt['new_refinement_guard'] and selected['guard']),source_sha256=checked,artifacts_sha256={v.name:r.sha(v) for v in sorted(OUT.iterdir())})
    manifest['stages'][1]=dict(expert=1,selected=selected,preserved_exactly=not improved,mode_frozen=True,encoder_frozen=True,nonlast_spectral_layers_frozen=True)
    r.write(OUT/'MANIFEST.json',manifest)
    print('C41_RADIUS2_TRAIN_COMPLETE','selected_from',manifest['selected_from'],'old_local',oldrow['joint'],'selected_local',selected['joint'],flush=True)


def evaluate(r):
    require(not RES.exists(), 'evaluation output exists')
    checked={}; mt=r.audit(OUT,checked)
    require(mt['variant']==NAME and mt['seed']==SEED and mt['budget']==r.BUDGET and mt['all_physics_guards'], 'variant contract')
    q=r.stage_module(41, SEED, OLD)
    q.direct_eval(RES,'C2',OUT,False)
    me=r.audit(RES,checked); old=r.audit(OLD_EVAL,checked)
    a=pd.read_csv(OLD_EVAL/'POINTWISE.csv').sort_values('sample_id').reset_index(drop=True)
    b=pd.read_csv(RES/'POINTWISE.csv').sort_values('sample_id').reset_index(drop=True)
    require(len(a)==len(b)==2000 and np.array_equal(a.sample_id,b.sample_id) and np.array_equal(a.expert,b.expert),'REF2000 pairing')
    require(np.allclose(a[['Mach','alpha','cr_ref','ci_ref']],b[['Mach','alpha','cr_ref','ci_ref']],rtol=0,atol=1e-12),'REF2000 coordinates')
    require(int(a.joint_pass_fd4.sum())==1833,'old REF result')
    mask=a.expert.to_numpy()==0
    require(np.array_equal(a.loc[mask,'joint_pass_fd4'],b.loc[mask,'joint_pass_fd4']),'B0 gate changed')
    require(np.array_equal(a.modal_pass_fd4,b.modal_pass_fd4),'modal gate changed')
    with np.load(OLD_EVAL/'PREDICTIONS.npz',allow_pickle=False) as x,np.load(RES/'PREDICTIONS.npz',allow_pickle=False) as y:
        require(np.array_equal(x['sample_id'],y['sample_id']),'prediction IDs')
        for k in ('cr','ci','p_real','p_imag','q_real','q_imag'):
            require(np.allclose(x[k][mask],y[k][mask],rtol=0,atol=1e-12),'B0 prediction changed '+k)
        for k in ('p_real','p_imag','q_real','q_imag'):
            require(np.allclose(x[k][~mask],y[k][~mask],rtol=0,atol=1e-12),'B1 modal prediction changed '+k)
    ph=pd.read_csv(RES/'PHYSICS_SAMPLE.csv'); joint=int(b.joint_pass_fd4.sum())
    require(joint==me['summary']['joint'] and me['optimizer_steps']==0 and me['checkpoint_selection_after_eval'] is False,'eval contract')
    accepted=bool(joint>=1981 and mt['all_physics_guards'] and ph.exploratory_guard.all())
    report=dict(status='C41_RADIUS2_EVAL_COMPLETE',seed=SEED,budget=r.BUDGET,selected_from=mt['selected_from'],joint=joint,pct=joint/20,old_joint=1833,recovered=int((~a.joint_pass_fd4&b.joint_pass_fd4).sum()),lost=int((a.joint_pass_fd4&~b.joint_pass_fd4).sum()),all_physics_guards=bool(mt['all_physics_guards'] and ph.exploratory_guard.all()),accepted_development=accepted,reference_scope='DEVELOPMENT_NOT_BLIND',robustness_established=False,train_manifest_sha256=r.sha(OUT/'MANIFEST.json'),eval_manifest_sha256=r.sha(RES/'MANIFEST.json'),checkpoint_sha256=r.sha(OUT/'CANDIDATE.pt'))
    r.write(RES.parent/(TAG+'_REPORT.json'),report)
    print(b.groupby('expert')[['spectral_pass','modal_pass_fd4','joint_pass_fd4']].agg(['sum','count']).to_string(),flush=True)
    print('C41_RADIUS2_RESULT',report,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('preflight','train','eval'),required=True);args=ap.parse_args()
    require(Path.cwd().name=='Part_III','repo cwd')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(SEED)
    r=load_replay()
    if args.mode=='preflight':
        require(not OUT.exists() and not RES.exists(),'output exists');context(r);print('C41_RADIUS2_PREFLIGHT_PASS',flush=True)
    elif args.mode=='train':train(r)
    else:evaluate(r)

if __name__=='__main__':main()
