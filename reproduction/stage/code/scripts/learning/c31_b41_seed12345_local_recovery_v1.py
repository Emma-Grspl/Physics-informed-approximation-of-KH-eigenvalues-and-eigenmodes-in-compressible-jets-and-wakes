#!/usr/bin/env python3
"""Isolated post-ablation recovery. Replay only failed local expert(s), max 60 blocks.
Reuse same N41/12345 global parent and successful expert(s). No REF-based selection.
"""
import argparse, ast, shutil, subprocess
from pathlib import Path

ROOT = Path.cwd().resolve()
BASE = ROOT/'results/learning/global_pinn'
RUN = BASE/'C31_B_C2_N_ABLATION_FINE_V1'
OLD = RUN/'N041/seed12345'
WORK = BASE/'C31_B41_SEED12345_LOCAL_RECOVERY_V1'/'N041/seed12345'
PIPE = ROOT/'code/scripts/learning/c31_b_c2_n_ablation_fine_pipeline_v1.py'
N, SEED = 41, 12345


def main():
    import importlib.util, sys
    import numpy as np
    import torch
    ap=argparse.ArgumentParser(); ap.add_argument('--audit', action='store_true'); args=ap.parse_args()
    subprocess.run(['sha256sum','-c','--quiet',str(RUN/'logs/SOURCES.sha256')],check=True,cwd=ROOT)
    spec=importlib.util.spec_from_file_location('fine_pipeline',PIPE)
    P=importlib.util.module_from_spec(spec); sys.modules[spec.name]=P; spec.loader.exec_module(P)
    need,sha,read,write,rel=P.need,P.sha,P.read,P.write,P.rel
    protocol=read(RUN/'PROTOCOL_MANIFEST.json')
    need(sha(PIPE)==protocol['pipeline_sha256'],'fine pipeline changed')
    for group in ('inputs_sha256','shared_runtime_sources_sha256'):
        for name,h in protocol[group].items(): need(sha(ROOT/name)==h,'source changed '+name)
    c=P.config(N); m=c['m']; budget=c['budget']; npre=c['npre']; local=c['local']
    oldmp=OLD/'PIPELINE_MANIFEST.json'; old=read(oldmp)
    need(old['status']=='SCIENTIFIC_GATE_FAILED' and old['reason']=='LOCAL_MARGIN_GATE_FAILED' and old['N']==N and old['seed']==SEED and old['budget']==budget and old['reference_evaluated'] is False,'unexpected original failure')
    need(not (OLD/'07_LOCK').exists() and not (OLD/'08_MODAL').exists(),'original run continued unexpectedly')
    need(not WORK.exists(),'recovery already exists')
    F=P.load(P.OLD,'historical_recovery_helpers'); F.BUDGET=budget
    oldlr=OLD/P.CAMPAIGNS['local']; oldsrc=OLD/'scripts'/P.NAMES['local']
    L=P.load(oldsrc,'original_local_recovery'); J=L.J
    A,C,Pr,y,gids,X,parent,gp,part=L.load_atlas()
    need(len(A)==N and np.array_equal(gids,c['part']['global_index']) and np.array_equal(X,c['part']['physics_xy']),'original data mismatch')
    need(parent.is_relative_to(OLD) and gp.is_relative_to(OLD),'external ancestor')
    ps=sha(parent); ds=J.DATA_SHA; geom=L.GEOMETRY_SHA
    pre=read(parent.parent/'PRETRAIN_MANIFEST.json')
    need(pre['initialization']=='FROM_SCRATCH' and pre['budget']==npre and pre['seed']==SEED and pre['checkpoint_sha256']==ps and set(pre['anchor_gids'])==set(m['pretrain_gids']),'pretraining ancestry mismatch')
    old_best=[]; old_manifests=[]; failed=[]
    for e,n in enumerate(local):
        d=oldlr/f'EXPERT_{e}'; lm,h=F.history(d,'LOCAL_SPECIALIZATION_COMPLETE')
        r=lm['best']; need(r==old['local_best'][e],'original best changed')
        need(lm['trainer_sha256']==sha(oldsrc) and lm['geometry_sha256']==geom and lm['paired_release_sha256']==ds and lm['original_B34_sha256']==ps and lm['global_unique_paired_budget']==N and lm['local_spectral_anchors']==lm['local_modal_anchors']==n and lm['spectral_only_anchors']==0 and lm['validation_labels_used'] is False and lm['reference_test_labels_used'] is False,'wrong original local provenance')
        need(lm['local_anchor_gids']==gids[part[f'anchor_mask_{e}']].tolist(),'wrong local IDs')
        need(sha(d/'FIXED_PHYSICS.npz')==lm['fixed_physics_sha256'],'fixed audit changed')
        old_best.append(r); old_manifests.append(lm)
        if not r['margin_pass']: failed.append(e)
        print('ORIGINAL_LOCAL',e,'N',n,'JOINT',r['train_joint_positive'],'SPEC_MAX',r['spectral_max'],'MODE_DIRECT_MAX',r['modal_direct_max'],'MARGIN_DEFICIT',r['margin_deficit'],'MARGIN_PASS',r['margin_pass'],flush=True)
    need(bool(failed),'no failed expert')
    # Derive the local recovery script from the exact original script, not a new objective.
    lr=WORK/P.CAMPAIGNS['local']; ls=WORK/'scripts'/P.NAMES['local']
    tree=ast.parse(oldsrc.read_text())
    P.assign(tree,'RUN',P.path_expr(lr))
    P.assign(tree,'INPUTS',P.path_expr(oldlr/'inputs'))
    main_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    outer=[n for n in main_node.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='n_outer' for t in n.targets)]
    need(len(outer)==1 and ast.unparse(outer[0].value)=='1 if args.smoke else 30','unexpected local iteration schedule')
    outer[0].value=P.expr('1 if args.smoke else 60')
    ast.fix_missing_locations(tree); src=ast.unparse(tree)+'\n'; compile(src,str(ls),'exec')
    # Reuse precisely the validated stages after local specialization.
    t=ast.parse(PIPE.read_text()); fn=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='main_run')
    starts=[i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='ci' for v in n.targets)]
    need(len(starts)==1,'downstream entry not unique')
    tail=fn.body[starts[0]:]
    # Tag the downstream manifest as a recovery, not a fourth independent seed.
    manifest_hits=0
    for node in ast.walk(ast.Module(body=tail,type_ignores=[])):
        if isinstance(node,ast.Dict) and any(isinstance(k,ast.Constant) and k.value=='frozen_tensors_independently_verified' for k in node.keys):
            node.keys.extend([ast.Constant('post_ablation_recovery'),ast.Constant('original_failed_manifest'),ast.Constant('original_failed_manifest_sha256'),ast.Constant('local_max_outer')]); node.values.extend([ast.Constant(True),ast.Constant(rel(oldmp)),ast.Constant(sha(oldmp)),ast.Constant(60)]); manifest_hits+=1
    need(manifest_hits==1,'downstream manifest not unique')
    wrapper=ast.parse('def downstream():\n    pass\n'); wrapper.body[0].body=tail; ast.fix_missing_locations(wrapper)
    tail_code=compile(wrapper,'<validated_fine_downstream_recovery>','exec')
    print('RECOVERY_PREFLIGHT_PASS','FAILED_EXPERTS',failed,'MAX_OUTER',60,flush=True)
    if args.audit: return
    need(torch.cuda.is_available(),'CUDA unavailable')
    device=torch.device('cuda'); torch.set_num_threads(1)
    WORK.mkdir(parents=True,exist_ok=False); (WORK/'scripts').mkdir(); lr.mkdir()
    with ls.open('x') as f: f.write(src)
    write(WORK/'RECOVERY_PROVENANCE.json',dict(status='POST_ABLATION_RECOVERY',N=N,seed=SEED,budget=budget,original_failed_manifest=rel(oldmp),original_failed_manifest_sha256=sha(oldmp),original_local_trainer=rel(oldsrc),original_local_trainer_sha256=sha(oldsrc),recovery_local_trainer_sha256=sha(ls),fine_pipeline_sha256=sha(PIPE),global_parent=rel(gp),global_parent_sha256=sha(gp),pretrain_checkpoint=rel(parent),pretrain_sha256=ps,failed_experts=failed,local_max_outer=60,original_local_max_outer=30,recovery_method='REPLAY_LOCAL_FROM_SAME_GLOBAL_PARENT',reference_labels_used_for_selection=False,original_results_unchanged=True))
    local_parents=[]
    for e,n in enumerate(local):
        oldd=oldlr/f'EXPERT_{e}'; d=lr/f'EXPERT_{e}'
        if e in failed: P.run(ls,'--expert',e)
        else:
            shutil.copytree(oldd,d)
            print('VALID_EXPERT_REUSED',e,flush=True)
        lm,h=F.history(d,'LOCAL_SPECIALIZATION_COMPLETE'); r=lm['best']
        need(lm['geometry_sha256']==geom and lm['paired_release_sha256']==ds and lm['original_B34_sha256']==ps and lm['local_spectral_anchors']==lm['local_modal_anchors']==n and lm['spectral_only_anchors']==0,'recovery local provenance changed')
        need(lm['local_anchor_gids']==old_manifests[e]['local_anchor_gids'],'local IDs changed')
        if e not in failed: need(r==old_best[e] and sha(d/'RUN_MANIFEST.json')==sha(oldd/'RUN_MANIFEST.json'),'valid expert changed')
        else: need(lm['trainer_sha256']==sha(ls),'wrong recovery trainer')
        with np.load(d/'FIXED_PHYSICS.npz') as a, np.load(oldd/'FIXED_PHYSICS.npz') as b:
            need(np.array_equal(a['xy'],b['xy']) and np.array_equal(a['y'],b['y']),'fixed physics coordinates changed')
        local_parents.append(r)
        print('RECOVERY_LOCAL_BEST',e,r['outer'],r['train_joint_positive'],r['margin_pass'],flush=True)
    def scientific_stop(reason,**details):
        write(WORK/'PIPELINE_MANIFEST.json',dict(status='SCIENTIFIC_GATE_FAILED',N=N,seed=SEED,budget=budget,reason=reason,reference_evaluated=False,post_ablation_recovery=True,original_failed_manifest=rel(oldmp),original_failed_manifest_sha256=sha(oldmp),**details))
        print('RECOVERY_SCIENTIFIC_GATE_FAILED',reason,flush=True)
    if not all(r['margin_pass'] for r in local_parents): return scientific_stop('LOCAL_MARGIN_GATE_FAILED',local_best=local_parents)
    # Execute original downstream body in its own namespace; bind only recovery paths and verified parents.
    env=dict(P.__dict__); env.update(N=N,seed=SEED,c=c,budget=budget,part=part,m=m,npre=npre,local=local,work=WORK,F=F,J=J,A=A,C=C,y=y,gids=gids,X=X,parent=parent,ps=ps,ds=ds,geom=geom,lr=lr,local_parents=local_parents,device=device,scientific_stop=scientific_stop)
    exec(tail_code,env); env['downstream']()
    need(sha(oldmp)==read(WORK/'RECOVERY_PROVENANCE.json')['original_failed_manifest_sha256'],'original failure changed')
    final=read(WORK/'PIPELINE_MANIFEST.json')
    print('RECOVERY_FINAL_STATUS',final['status'],'JOINT',final.get('joint_positive_count'),flush=True)

if __name__=='__main__': main()
