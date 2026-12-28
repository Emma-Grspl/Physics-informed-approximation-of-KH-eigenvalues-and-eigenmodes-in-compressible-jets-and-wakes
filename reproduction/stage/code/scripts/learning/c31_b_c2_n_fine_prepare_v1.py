#!/usr/bin/env python3
"""Freeze the completed coarse sweep, then prepare N41/N40/N39 using its frozen removal order.
No training, no new classical calculations, no REF2000 evaluation.
Run in $WORK/Part_III.
"""
from pathlib import Path
import argparse, ast, hashlib, json, subprocess, sys
import numpy as np
import pandas as pd

ROOT=Path.cwd().resolve()
BASE=ROOT/'results/learning/global_pinn'
AN=ROOT/'results/analysis'
CODE=ROOT/'code/scripts/learning'
ACODE=ROOT/'code/scripts/analysis'
DATA=ROOT/'assets/anchors/C31_B42/C31_B42_C2_N_ABLATION_V1'
PREP=BASE/'C31_B_C2_N_ABLATION_PREPARATION_V1'
RUN=BASE/'C31_B_C2_N_ABLATION_V1'
N42=AN/'C31_B42_C2_N042_FINAL_3SEEDS_V1'
FROZEN=AN/'C31_B_C2_N_ABLATION_SWEEP_FREEZE_V1'
FINE_DATA=DATA.with_name('C31_B42_C2_N_ABLATION_FINE_V1')
FINE_PREP=PREP.with_name('C31_B_C2_N_ABLATION_FINE_PREPARATION_V1')
FINE_RUN=RUN.with_name('C31_B_C2_N_ABLATION_FINE_V1')
GEOM=ACODE/'c31_b42_c2_budget_geometry_v1.py'
ADAPTER=CODE/'c31_c2_budget_adapter_v1_fix1.py'
PIPE=CODE/'c31_b_c2_n_ablation_pipeline_v1.py'
NEW_GEOM=ACODE/'c31_b42_c2_budget_geometry_fine_v1.py'
NEW_ADAPTER=CODE/'c31_c2_budget_adapter_fine_v1.py'
NEW_PIPE=CODE/'c31_b_c2_n_ablation_fine_pipeline_v1.py'
SEEDS=(34567,12345,54321)
FINE=(41,40,39)
EXPECTED={42:(1991,2000,1985),38:(1980,1955,1991),34:(1975,1972,1991),30:(1924,1913,1849),26:(1939,1896,1981),22:(1938,1886,1927)}

def need(ok,msg):
    if not bool(ok): raise RuntimeError('FINE_PREP_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def rel(p): return str(Path(p).relative_to(ROOT))
def write(p,obj):
    with Path(p).open('x') as f: json.dump(obj,f,indent=2,allow_nan=False); f.write('\n')
def checks(p): subprocess.run(['sha256sum','-c','--quiet',str(p)],cwd=ROOT,check=True)
def run(p,*args): subprocess.run([sys.executable,'-B',str(p),*args],cwd=ROOT,check=True)
def checksums(p):
    return {name: h for h,name in (line.split(maxsplit=1) for line in p.read_text().splitlines() if line.strip())}
def verify_inputs():
    for p,h in ((N42/'FINAL_BASELINE_MANIFEST.json','1382d94e6f42c483da2655f907effeedba39de168841ff77582f2011122ad0f3'),(DATA/'ABLATION_MANIFEST.json','087549963fae26f2875e02280313a9b77c5d39fe3008524d4a0e6f7a908fa226'),(PREP/'PREPARATION_MANIFEST.json','89a3f9b8b67f25dc456efafd031f1660809c7cbd10a8815f61f2104e15c6321e'),(PIPE,'6db046e7dc1945aa9e0de51cc32ef163445e9ae68097e5150cbbcb76abaddce9'),(ADAPTER,'ba9107f76059fae50b23c169396085f1ea81cbdb07a70a3d771b358b87d7dd1e')):
        need(sha(p)==h,p)
    for p in (N42/'SOURCES.sha256', DATA/'SOURCES.sha256', PREP/'SOURCES.sha256',RUN/'logs/SOURCES.sha256'): checks(p)
    need(sha(GEOM)==checksums(DATA/'SOURCES.sha256')[rel(GEOM)],'geometry source changed')

def freeze():
    need(not FROZEN.exists(),'coarse freeze already exists')
    verify_inputs()
    sources={}; records={}; rows=[]; failures=[]
    def register(p,expected=None):
        p=Path(p); h=sha(p); name=rel(p)
        if expected is not None: need(h==expected,'digest mismatch '+name)
        if name in sources: need(h==sources[name],'file changed '+name)
        sources[name]=h
    for N,counts in EXPECTED.items():
        for seed,count in zip(SEEDS,counts):
            if N==42:
                m=read(N42/'FINAL_BASELINE_MANIFEST.json')['realizations'][str(seed)]
                cp=ROOT/m['checkpoint']; sp=ROOT/m['reference_summary']; hp=m['checkpoint_sha256']; hs=m['reference_summary_sha256']; pg=m['physics_gate_pass']; pm=N42/'FINAL_BASELINE_MANIFEST.json'
            else:
                d=RUN/f'N{N:03d}'/f'seed{seed}'; pm=d/'PIPELINE_MANIFEST.json'; m=read(pm)
                need(m['status']=='FULL_PIPELINE_COMPLETE' and m['N']==N and m['seed']==seed,'incomplete realization')
                need(m['budget']==dict(spectral=N,modal=N,unique_coordinates=N,spectral_only=0),'wrong budget')
                need(m['initialization']=='FROM_SCRATCH' and m['historical_weights_used_for_training'] is False and m['reference_labels_used_for_training'] is False and m['frozen_tensors_independently_verified'],'bad ancestry')
                register(ROOT/m['pretrain_checkpoint'],m['pretrain_sha256'])
                for name,h in m['adapted_sources_sha256'].items(): register(ROOT/name,h)
                cp=ROOT/m['selected_checkpoint']; sp=ROOT/m['reference_summary']; hp=m['selected_checkpoint_sha256']; hs=m['reference_summary_sha256']; pg=m['physics_gate_pass']
                need(m['strict_99_pass']==(count>=1981),'strict verdict mismatch')
            register(cp,hp); register(sp,hs); register(pm)
            summary=read(sp); need(summary['checkpoint_sha256']==hp,'wrong checkpoint')
            need(summary['supervision']==dict(spectral=N,modal=N,unique_coordinates=N,spectral_only=0),'reference budget mismatch')
            need(summary['trainer_updates']==0 and summary['new_classical_calculations']==0,'evaluation modified training')
            for name,h in summary['artifacts_sha256'].items(): register(sp.parent/name,h)
            p=pd.read_csv(sp.parent/'POINTWISE_B_2000.csv'); need(np.array_equal(p.sample_id.to_numpy(),np.arange(2000,4000)),'wrong REF IDs')
            spec=p.spectral_error<.02; mode=p.modal_error<.05; pos=p.ci_pred>0; joint=spec&mode&pos
            for k,v in [('spectral_pass',spec),('modal_pass',mode),('positive_pass',pos),('joint_positive_pass',joint)]:
                need(np.array_equal(p[k],v) and int(v.sum())==summary['overall'][k],'metric mismatch '+k)
            need(int(joint.sum())==count,'wrong joint count')
            row=dict(N=N,seed=seed,spectral=int(spec.sum()),modal=int(mode.sum()),positive=int(pos.sum()),joint=count,joint_pct=count/20.,strict99=count>=1981,physics_gate=pg,spectral_mean_pct=100*p.spectral_error.mean(),modal_mean_pct=100*p.modal_error.mean(),spectral_max_pct=100*p.spectral_error.max(),modal_max_pct=100*p.modal_error.max())
            rows.append(row); f=p.loc[~joint].copy(); f.insert(0,'seed',seed); f.insert(0,'N',N); failures.append(f)
            records[f'N{N:03d}_seed{seed}']=dict(checkpoint=rel(cp),checkpoint_sha256=hp,reference_summary=rel(sp),reference_summary_sha256=hs,pipeline_manifest=rel(pm),pipeline_manifest_sha256=sha(pm))
            print('REALIZATION_FREEZE_PASS',N,seed,count,flush=True)
    # Include every artifact of the three new coarse-sweep directories and checksummed inputs.
    for d in (DATA,PREP,RUN):
        for p in sorted(d.rglob('*')):
            if p.is_file(): register(p)
    for p in (DATA/'SOURCES.sha256',PREP/'SOURCES.sha256',RUN/'logs/SOURCES.sha256'):
        for name,h in checksums(p).items(): register(ROOT/name,h)
    register(N42/'FINAL_BASELINE_MANIFEST.json'); register(Path(__file__).resolve())
    protocol=read(RUN/'PROTOCOL_MANIFEST.json')
    for key in ('inputs_sha256','shared_runtime_sources_sha256'):
        for name,h in protocol[key].items(): register(ROOT/name,h)
    df=pd.DataFrame(rows); stat=[]
    for N in EXPECTED:
        q=df[df.N==N]; x=q.joint_pct.to_numpy(); stat.append(dict(N=N,mean_pct=float(x.mean()),sample_std_pct=float(x.std(ddof=1)),minimum_pct=float(x.min()),strict99_pass=bool(q.strict99.all())))
    FROZEN.mkdir(parents=True,exist_ok=False)
    for name,table in [('REALIZATIONS.csv',df),('BUDGET_ROBUSTNESS.csv',pd.DataFrame(stat)),('REF2000_FAILURES.csv',pd.concat(failures,ignore_index=True))]:
        p=FROZEN/name; table.to_csv(p,index=False,mode='x'); register(p)
    mp=FROZEN/'MANIFEST.json'; write(mp,dict(status='COARSE_SWEEP_FROZEN',new_realizations=15,total_realizations=18,strict_minimum_count=1981,smallest_tested_passing_budget=42,independent_blind_validation=False,reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',statistics=stat,realizations=records,source_sha256=sources))
    with (FROZEN/'SOURCES.sha256').open('x') as f:
        for name,h in sorted(sources.items()): f.write(f'{h}  {name}\n')
        f.write(f'{sha(mp)}  {rel(mp)}\n')
    with (FROZEN/'FILES.txt').open('x') as f:
        for name in sorted(sources): f.write(name+'\n')
        for p in (mp,FROZEN/'SOURCES.sha256',FROZEN/'FILES.txt'): f.write(rel(p)+'\n')
    checks(FROZEN/'SOURCES.sha256'); print('COARSE_SWEEP_FREEZE_PASS',sha(mp),flush=True)

def assign(tree,name,value):
    hits=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)]
    need(len(hits)==1,'assignment not unique: '+name)
    hits[0].value=ast.parse(value,mode='eval').body

def emit(tree,path):
    need(not path.exists(),path); ast.fix_missing_locations(tree); text=ast.unparse(tree)+'\n'; compile(text,str(path),'exec')
    with path.open('x') as f:f.write(text)

def prepare():
    verify_inputs(); checks(FROZEN/'SOURCES.sha256')
    for p in (FINE_DATA,FINE_PREP,FINE_RUN,NEW_GEOM,NEW_ADAPTER,NEW_PIPE): need(not p.exists(),p)
    sel=read(DATA/'GEOMETRY_SELECTION.json'); full=sel['subsets']['42']; previous=sel['subsets']['38']; removals=sel['removals'][:4]
    need([r['remaining_budget'] for r in removals]==[41,40,39,38] and all(r['target_budget']==38 for r in removals),'unexpected removal order')
    order=[r['removed_gid'] for r in removals]; need(set(full['gids'])-set(order)==set(previous['gids']),'N38 nesting mismatch')
    old_ids=set(full['pretrain_gids']); budgets={42:34}; expected={}; active=set(full['gids'])
    for N,gid in zip(FINE,order):
        active.remove(gid); budgets[N]=len(active&old_ids); expected[N]=set(active)
        print('FINE_BUDGET_PLAN',N,'PRE',budgets[N],'REMOVED',order[:42-N],flush=True)
    need(set(previous['gids']).issubset(expected[39]),'N39 not nested over N38')
    # Reuse the original data generator, but constrain its removal choice to the frozen prefix.
    tree=ast.parse(GEOM.read_text()); assign(tree,'OUT',f'Path({str(FINE_DATA)!r})'); assign(tree,'BUDGETS',repr(budgets))
    rank=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='rank')
    returns=[n for n in ast.walk(rank) if isinstance(n,ast.Return)]; need(len(returns)==1 and isinstance(returns[0].value,ast.Tuple),'unexpected rank structure')
    returns[0].value.elts.insert(0,ast.parse(f'{order!r}.index(int(gids[removed])) if int(gids[removed]) in {order!r} else 1000',mode='eval').body)
    for node in ast.walk(tree):
        if isinstance(node,ast.Dict):
            for i,k in enumerate(node.keys):
                if isinstance(k,ast.Constant) and k.value=='n_new_pipelines':
                    need(isinstance(node.values[i],ast.Constant) and node.values[i].value==15,'unexpected pipeline count'); node.values[i]=ast.Constant(9)
    emit(tree,NEW_GEOM); run(NEW_GEOM); checks(FINE_DATA/'SOURCES.sha256')
    fs=read(FINE_DATA/'GEOMETRY_SELECTION.json')
    need([r['removed_gid'] for r in fs['removals']]==order[:3],'fine removal order changed')
    for N in FINE:
        q=fs['subsets'][str(N)]; need(set(q['gids'])==expected[N] and set(q['pretrain_gids'])==expected[N]&old_ids,'fine subset mismatch')
    # Keep the already validated adapter and pipeline, changing only top-level bindings.
    tree=ast.parse(ADAPTER.read_text()); assign(tree,'DATA',f'Path({str(FINE_DATA)!r})'); assign(tree,'OUT',f'Path({str(FINE_PREP)!r})'); assign(tree,'BUDGETS',repr(FINE)); assign(tree,'EXPECTED_ABLATION_SHA',repr(sha(FINE_DATA/'ABLATION_MANIFEST.json')))
    emit(tree,NEW_ADAPTER); run(NEW_ADAPTER); checks(FINE_PREP/'SOURCES.sha256')
    tree=ast.parse(PIPE.read_text()); assign(tree,'DATA',f'Path({str(FINE_DATA)!r})'); assign(tree,'PREP',f'Path({str(FINE_PREP)!r})'); assign(tree,'RUN',f'Path({str(FINE_RUN)!r})'); assign(tree,'BUDGETS',repr(FINE))
    # Preserve the old pinned N42 and historical helper hashes, add the new manifests and the frozen removal source.
    old=ROOT/'code/scripts/learning/c31_b42_c2_full_seed_pipeline_v1.py'; need(sha(old)=='b9c801000f0d0e4d828a2b80041eacb0a4f323b6a4a23c3aa9678a054b3f3206','historical helper changed')
    refs=[N42/'FINAL_BASELINE_MANIFEST.json',FINE_DATA/'ABLATION_MANIFEST.json',FINE_PREP/'PREPARATION_MANIFEST.json',old,DATA/'GEOMETRY_SELECTION.json',FROZEN/'MANIFEST.json']
    assign(tree,'EXPECTED','{'+', '.join(f'Path({str(p)!r}): {sha(p)!r}' for p in refs)+'}')
    emit(tree,NEW_PIPE); run(NEW_PIPE,'--preflight')
    print('FINE_N41_N40_N39_PREFLIGHT_PASS',sha(NEW_PIPE),flush=True)
    print('NO_TRAINING_PERFORMED NO_NEW_CLASSICAL_CALCULATIONS NO_N42_TRAINING',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['freeze','prepare']); a=ap.parse_args(); (freeze if a.action=='freeze' else prepare)()
if __name__=='__main__': main()
