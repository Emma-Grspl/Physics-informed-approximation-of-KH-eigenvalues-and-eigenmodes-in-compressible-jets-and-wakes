#!/usr/bin/env python3
"""C31 B35: controlled continuation of frozen B34, joint physics-constrained training.

Variants:
  joint34       unchanged supervised 34 spectral+modal anchors.
  joint34plus128  34 spectral+modal anchors and 128 geometrically sampled C11
                  spectral TRAIN references (no extra modal supervision).
All six B34 loss terms retained. C11 validation labels never used for gradients.
No V55 TEST labels used for training or model selection.
Original B34 checkpoint and source files are strictly read-only.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

ROOT=Path.cwd()
BASE=ROOT/'results/learning/global_pinn/C26_B34_wcr08_v1_train/B_N034_seed34567_steps10000'
ANCH=ROOT/'assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv'
EVAL=ROOT/'assets/anchors/C26_B34_wcr08_v1/C12D_EVAL_B_N034.csv'
MODES=ROOT/'classical_ref/modal/C11/slices'
MODAL_INDEX=ROOT/'assets/manifests/classical_global_v1/C11_MODAL_PRODUCTION_INDEX.csv'
SPECTRUM=ROOT/'classical_ref/spectral/C11/reference_jet_all_full.csv'
TEST=ROOT/'results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1/CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'
MODELFILE=ROOT/'code/models/global_kh_pinn.py'
TRAINFILE=ROOT/'code/scripts/learning/c26_train_v1.py'
OUT=ROOT/'results/learning/global_pinn/C31_B35_JOINT_V1'
SHA_CK='b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509'
SHA_MODEL='d0fba3e49b1eea5ca3277c6cf05bfaf5f6c97421d0da83c099db3987e1ed7765'
SHA_TRAIN='c61ff3b51e6168f809c2f196fd8e17da2188e63ce5cd6d3e25fc9a34cb515933'
WEIGHTS={'pde':100.0,'robin':3.0,'cr_anchor':8.0,'ci_anchor':6.0,'mode_anchor':.6,'ci_negative':100.0}
SEED=20261121
VAL_FRACTION=.20
STRATA=(.005,.01,.05,.15)
BUDGET_BY_STRATUM=(24,24,32,24,24)


def need(b,msg):
    if not b: raise RuntimeError('STOP: '+msg)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def read(path):
    need(path.is_file(),'missing '+str(path))
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def xykey(r):return (round(float(r['Mach']),10),round(float(r['alpha']),10))

def xy_c(rows):
    xy=np.asarray([[float(r['Mach']),float(r['alpha'])] for r in rows],dtype=np.float64)
    c=np.asarray([complex(float(r['cr_ref']),float(r['ci_ref'])) for r in rows],dtype=np.complex128)
    need(np.isfinite(xy).all() and np.isfinite(c).all(),'nonfinite dataset')
    return xy,c

def stratum(row):
    return int(np.searchsorted(STRATA,float(row['alpha']),side='right'))

def hkey(row,salt):
    s=f'{SEED}|{salt}|{row["global_index"]}|{float(row["Mach"]):.12g}|{float(row["alpha"]):.12g}'
    return hashlib.sha256(s.encode('ascii')).hexdigest()

def build_split(anchors,eval_rows,spectrum,test_rows):
    need(len(anchors)==34 and len(eval_rows)==5369,'B34 original dataset sizes not 34 / 5369')
    need(all('global_index' in r for r in anchors+eval_rows),'global_index absent')
    ka=[xykey(r) for r in anchors];ke=[xykey(r) for r in eval_rows]
    need(len(set(ka))==34 and len(set(ke))==5369 and not (set(ka)&set(ke)),'TRAIN C11 overlap')
    need(len(set(r['global_index'] for r in anchors+eval_rows))==5403,'duplicate C11 global indices')
    kt_b={xykey(r) for r in test_rows if r.get('branch')=='B'}
    kt={xykey(r) for r in test_rows}
    need(len(kt_b)==2000 and len(test_rows)==4000,'V55 TEST mismatch')
    need(not ((set(ka)|set(ke))&kt),'C11 spectral source overlaps V55 B TEST')
    grouped=defaultdict(list)
    for row in eval_rows:grouped[stratum(row)].append(row)
    need(len(grouped)==5,'not all five alpha strata populated')
    val=[];train_pool=[]
    for k in range(5):
        v=sorted(grouped[k],key=lambda r:hkey(r,'validation'))
        n=max(1,round(VAL_FRACTION*len(v)))
        val+=v[:n];train_pool+=v[n:]
    # Purely geometric stratified farthest-point selection; no error or label used.
    extras=[]
    for k,n in enumerate(BUDGET_BY_STRATUM):
        subset=[r for r in train_pool if stratum(r)==k]
        need(len(subset)>=n,f'insufficient TRAIN candidates for stratum {k}')
        subset=sorted(subset,key=lambda r:hkey(r,'spectral_extra'))
        xy=np.asarray([[float(r['Mach'])/1.493, math.log10(float(r['alpha']))] for r in subset])
        # Normalize log(alpha) within stratum to retain comparable spatial scales.
        xy[:,1]=(xy[:,1]-xy[:,1].min())/max(float(np.ptp(xy[:,1])),1e-12)
        anchor_xy=np.asarray([[float(r['Mach'])/1.493, math.log10(float(r['alpha']))] for r in anchors])
        anchor_xy[:,1]=(anchor_xy[:,1]-math.log10(min(float(r['alpha']) for r in subset)))/max(math.log10(max(float(r['alpha']) for r in subset))-math.log10(min(float(r['alpha']) for r in subset)),1e-12)
        # Existing anchors are included to encourage coverage rather than clustering.
        d2=((xy[:,None,:]-anchor_xy[None,:,:])**2).sum(axis=2).min(axis=1)
        chosen=[]
        for i in range(n):
            j=int(np.argmax(d2))
            chosen.append(subset[j])
            d2=np.minimum(d2,((xy-xy[j])**2).sum(axis=1))
            d2[j]=-1.0
        extras+=chosen
    need(len(extras)==128 and len(set(xykey(r) for r in extras))==128,'bad extra selection')
    kv={xykey(r) for r in val};kx={xykey(r) for r in extras}
    need(not kv&kx and not kx&set(ka),'extra/validation/original overlap')
    # Exclude validation and TEST coordinates from the *continuation* PDE collocation pool.
    phys=[r for r in spectrum if r.get('branch')=='B' and xykey(r) not in kv and xykey(r) not in kt]
    need(len(phys)>500,'physical collocation pool too small')
    need(not {xykey(r) for r in phys}&kv,'validation coordinates in physics')
    need(not {xykey(r) for r in phys}&kt,'V55 TEST coordinates in physics')
    return val,train_pool,extras,phys

def data_fingerprint(rows):
    s='\n'.join(f'{r["global_index"]}|{float(r["Mach"]):.12g}|{float(r["alpha"]):.12g}' for r in rows)
    return hashlib.sha256(s.encode()).hexdigest()

def prepare():
    need(ROOT.name=='Part_III','cd "$WORK/Part_III" first')
    for p,expected in [(BASE/'checkpoint.pt',SHA_CK),(MODELFILE,SHA_MODEL),(TRAINFILE,SHA_TRAIN)]:
        need(sha(p)==expected,'source SHA changed: '+str(p))
    st=json.loads((BASE/'status.json').read_text())
    need(st['status']=='PASS' and st['branch']=='B' and st['anchor_budget']==34 and st['completed_steps']==10000,
         'wrong B34 status')
    need(all(abs(float(st['weights'][k])-v)<1e-14 for k,v in WEIGHTS.items()),'B34 weights changed')
    a=read(ANCH); e=read(EVAL); s=read(SPECTRUM); t=read(TEST)
    val,trainpool,extra,phys=build_split(a,e,s,t)
    sha_sources={name:sha(p) for name,p in [('anchors',ANCH),('c11_nonanchor',EVAL),('c11_spectral',SPECTRUM),('v55_test',TEST),('modal_index',MODAL_INDEX)]}
    return a,val,extra,phys,sha_sources,{'validation':data_fingerprint(val),'spectral_extra':data_fingerprint(extra),'phys':data_fingerprint(phys)}

def load_model(device):
    spec=importlib.util.spec_from_file_location('c31_b35_frozen_model_source',MODELFILE)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    ck=torch.load(BASE/'checkpoint.pt',map_location='cpu',weights_only=False)
    need(ck['branch']=='B' and ck['seed']==34567 and ck['steps']==10000 and ck['budget']==34,'wrong checkpoint metadata')
    model=module.GlobalKHPINN(branch='B',**ck['config']).to(device=device,dtype=torch.float64)
    model.load_state_dict(ck['model'],strict=True)
    return model,module

def load_modes(anchor_rows):
    ref_y=None; modes=[]
    for r in anchor_rows:
        with np.load(MODES/r['modal_slice_file'],allow_pickle=False) as z:
            y=np.asarray(z['y'],dtype=np.float64)
            gids=np.atleast_1d(np.asarray(z['global_index'],dtype=int)).reshape(-1)
            idx=np.flatnonzero(gids==int(r['global_index']))
            need(len(idx)==1,'modal gid not unique: '+r['global_index'])
            real=np.asarray(z['p_real'],dtype=np.float64);imag=np.asarray(z['p_imag'],dtype=np.float64)
            if real.ndim==1:real=real[None,:]
            if imag.ndim==1:imag=imag[None,:]
            p=real[int(idx[0])]+1j*imag[int(idx[0])]
        if ref_y is None:ref_y=y
        need(np.array_equal(y,ref_y),'modal y grid mismatch')
        modes.append(p)
    p=np.stack(modes)
    ig=int(np.argmin(np.abs(ref_y-1.0)))
    need(np.min(abs(p[:,ig]))>1e-10,'gauge value near zero')
    p=p/p[:,ig,None]
    positive=ref_y>=0
    return ref_y[positive],p[:,positive]

def load_validation_modes(val):
    """Independent C11 pressure-mode references where existing C11 modal index permits."""
    idx={int(r['global_index']):r for r in read(MODAL_INDEX) if r['branch']=='B'}
    available=[r for r in val if int(r['global_index']) in idx]
    need(len(available)>=150,'fewer than 150 C11 validation modal references available')
    # Fixed geometry-independent subset: precommitted hash sampling within alpha strata.
    group=defaultdict(list)
    for r in available:group[stratum(r)].append(r)
    selected=[]
    for k in range(5):
        v=sorted(group[k],key=lambda r:hkey(r,'modal_holdout'))
        selected+=v[:min(64,len(v))]
    need(len(selected)>=150,'insufficient validation mode subset after strata')
    cache={};norm=[];yref=None
    for r in selected:
        meta=idx[int(r['global_index'])]
        fn=str(meta['slice_file']); path=MODES/fn
        if fn not in cache:
            with np.load(path,allow_pickle=False) as z:
                cache[fn]=(np.asarray(z['y'],float),np.atleast_1d(np.asarray(z['global_index'],int)).reshape(-1),
                           np.asarray(z['p_real'],float),np.asarray(z['p_imag'],float))
        y,gids,pr,pi=cache[fn]
        if yref is None:yref=y
        need(np.array_equal(y,yref),'validation pressure grids mismatch')
        hits=np.flatnonzero(gids==int(r['global_index']))
        need(len(hits)==1,'validation pressure gid mismatch')
        if pr.ndim==1:pr=pr[None,:]
        if pi.ndim==1:pi=pi[None,:]
        norm.append(pr[int(hits[0])]+1j*pi[int(hits[0])])
    pref=np.asarray(norm,dtype=np.complex128)
    ig=int(np.argmin(np.abs(yref-1.0)))
    need(np.min(abs(pref[:,ig]))>1e-10,'bad validation modal gauge')
    pref/=pref[:,ig,None]
    pos=yref>=0
    return selected,yref[pos],pref[:,pos]


def tensor_xy_c(rows,device):
    xy,c=xy_c(rows)
    return (torch.from_numpy(xy[:,0:1]).to(device),torch.from_numpy(xy[:,1:2]).to(device),
            torch.from_numpy(c.real.copy()).reshape(-1,1).to(device),torch.from_numpy(c.imag.copy()).reshape(-1,1).to(device))

def score(model,rows,device,with_flags=False):
    M,A,cr,ci=tensor_xy_c(rows,device)
    pred=[]
    model.eval()
    with torch.no_grad():
        for idx in range(0,len(rows),256):
            pr,pi=model.eigenvalue(M[idx:idx+256],A[idx:idx+256]);pred.append(pr.detach().cpu().numpy().reshape(-1)+1j*pi.detach().cpu().numpy().reshape(-1))
    cp=np.concatenate(pred)
    cref=cr.cpu().numpy().reshape(-1)+1j*ci.cpu().numpy().reshape(-1)
    err=abs(cp-cref)/abs(cref)
    need(np.isfinite(err).all(),'nonfinite validation spectral error')
    d={'n':len(rows),'spectral_pass':int(np.sum(err<.02)),'spectral_rate_pct':100*float(np.mean(err<.02)),
            'spectral_p95_pct':100*float(np.quantile(err,.95)),
            'negative_ci':int(np.sum(cp.imag<0)),
            'complex_rel_mean_pct':100*float(np.mean(err))}
    if with_flags:d['_pointwise_flags']=(err<.02).tolist()
    return d

def mode_score(model,yref,pref,anchor_rows,device,with_flags=False):
    M,A,_,_=tensor_xy_c(anchor_rows,device)
    inds=np.unique(np.linspace(0,len(yref)-1,128).round().astype(int))
    ny=len(inds)
    mr=M.repeat_interleave(ny,dim=0);ar=A.repeat_interleave(ny,dim=0)
    yt=torch.from_numpy(np.tile(yref[inds],len(anchor_rows))[:,None]).to(device)
    with torch.no_grad():
        out=model(mr,ar,yt)
    p=out['pr'].reshape(len(anchor_rows),ny).detach().cpu().numpy()+1j*out['pi'].reshape(len(anchor_rows),ny).detach().cpu().numpy()
    ref=pref[:,inds]
    err=np.linalg.norm(p-ref,axis=1)/np.linalg.norm(ref,axis=1)
    d={'n':len(err),'modal_pass':int(np.sum(err<.05)),'modal_l2_max_pct':100*float(err.max()),
            'modal_l2_mean_pct':100*float(err.mean())}
    if with_flags:d['_pointwise_flags']=(err<.05).tolist()
    return d

def train(args):
    a,val,extra,phys,sources,splits=prepare()
    need(args.variant in ('joint34','joint34plus128'),'unknown variant')
    need(args.steps>=1 and args.steps<=5000,'unsafe steps')
    need(1e-7<=args.lr<=1e-4,'unsafe LR')
    run=OUT/(args.variant+f'_steps{args.steps}_lr{args.lr:.0e}')
    if args.action=='train':
        need(not run.exists(),'output exists, refusing overwrite: '+str(run))
        need(torch.cuda.is_available(),'PRODUCTION requires GPU (CUDA missing)')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(1)
    torch.manual_seed(SEED);np.random.seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    rng=np.random.default_rng(SEED)
    model,mod=load_model(device)
    yref,pref=load_modes(a)
    val_modal_rows,yval,pval=load_validation_modes(val)
    orig=tensor_xy_c(a,device);more=tensor_xy_c(extra,device)
    yinds=np.unique(np.linspace(0,len(yref)-1,128).round().astype(int))
    pmr=orig[0].repeat_interleave(len(yinds),dim=0)
    par=orig[1].repeat_interleave(len(yinds),dim=0)
    pyt=torch.from_numpy(np.tile(yref[yinds],len(a))[:,None]).to(device)
    rr=torch.from_numpy(pref[:,yinds].real.copy()).to(device)
    ri=torch.from_numpy(pref[:,yinds].imag.copy()).to(device)
    den=(rr.square()+ri.square()).sum(dim=1)
    ps=np.asarray([[float(r['Mach']),float(r['alpha'])] for r in phys],dtype=np.float64)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    snapshots=[]
    def report(step):
        tr=score(model,a,device);ev=score(model,val,device);mo=mode_score(model,yref,pref,a,device)
        vm=mode_score(model,yval,pval,val_modal_rows,device,with_flags=True)
        vs=score(model,val_modal_rows,device,with_flags=True)
        vf=vm.pop('_pointwise_flags'); sf=vs.pop('_pointwise_flags')
        joint=sum(bool(x) and bool(y) for x,y in zip(vf,sf))
        joint_summary={'n':len(vf),'spectral_pass':vs['spectral_pass'],
                       'modal_pass':vm['modal_pass'],'joint_pass':joint,
                       'joint_rate_pct':100*joint/len(vf)}
        out={'step':step,'original_34':tr,'c11_fixed_validation':ev,'modal_34':mo,
             'c11_validation_modal_subset':vm,'c11_validation_joint_subset':joint_summary}
        snapshots.append(out)
        print(f'B35 {args.variant} STEP {step:4d} TRAIN {tr["spectral_pass"]}/34 '
              f'VALIDATION {ev["spectral_pass"]}/{ev["n"]} ({ev["spectral_rate_pct"]:.3f}%) '
              f'VAL_neg_ci {ev["negative_ci"]} '
              f'MODAL_TRAIN {mo["modal_pass"]}/34 '
              f'VAL_MODAL {vm["modal_pass"]}/{vm["n"]} '
              f'VAL_JOINT {joint}/{len(vf)} ({100*joint/len(vf):.2f}%)',flush=True)
    print('B35 VERSION 1; source checkpoint SHA:',SHA_CK,flush=True)
    print('variant:',args.variant,'device:',device,'steps:',args.steps,'LR:',args.lr,flush=True)
    print('C11 validation n:',len(val),'C11 extra TRAIN spectral:',128 if args.variant=='joint34plus128' else 0,
          'physics collocation coordinate pool:',len(phys),'DATA SHA:',splits,flush=True)
    report(0)
    for step in range(1,args.steps+1):
        model.train()
        ids=rng.integers(0,len(ps),size=512)
        M=torch.from_numpy(ps[ids,0:1]).to(device)
        A=torch.from_numpy(ps[ids,1:2]).to(device)
        y_np=np.concatenate([rng.uniform(0,4,384),rng.uniform(4,15,128)])
        rng.shuffle(y_np)
        y=torch.from_numpy(y_np[:,None]).to(device).requires_grad_(True)
        v=model(M,A,y)
        er,ei=mod.multiplied_pressure_residual(M=M,alpha=A,y=y,
            cr=v['cr'],ci=v['ci'],pr=v['pr'],pi=v['pi'])
        lpde=(er.square()+ei.square()).mean()
        yl=torch.full((512,1),15.0,dtype=torch.float64,device=device,requires_grad=True)
        vl=model(M,A,yl)
        br,bi=mod.asymptotic_robin_residual(M=M,alpha=A,y=yl,
            cr=vl['cr'],ci=vl['ci'],pr=vl['pr'],pi=vl['pi'])
        lrobin=(br.square()+bi.square()).mean()
        c0r,c0i=model.eigenvalue(orig[0],orig[1])
        lcr0=(c0r-orig[2]).square().mean();lci0=(c0i-orig[3]).square().mean()
        if args.variant=='joint34plus128':
            cer,cei=model.eigenvalue(more[0],more[1])
            lcr=.5*lcr0+.5*(cer-more[2]).square().mean()
            lci=.5*lci0+.5*(cei-more[3]).square().mean()
        else:lcr,lci=lcr0,lci0
        outm=model(pmr,par,pyt)
        pr=outm['pr'].reshape(34,len(yinds));pi=outm['pi'].reshape(34,len(yinds))
        lmode=((pr-rr).square()+(pi-ri).square()).sum(dim=1).div(den).mean()
        lneg=torch.relu(-v['ci']).square().mean()
        losses={'pde':lpde,'robin':lrobin,'cr_anchor':lcr,'ci_anchor':lci,
                'mode_anchor':lmode,'ci_negative':lneg}
        total=sum(WEIGHTS[k]*t for k,t in losses.items())
        need(bool(torch.isfinite(total).item()),f'nonfinite loss at step {step}')
        opt.zero_grad(set_to_none=True);total.backward()
        need(all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),
             f'nonfinite gradients at step {step}')
        opt.step()
        if step==1 or step%250==0 or step==args.steps:
            print(f'B35 LOSS step {step}: total={total.detach().item():.6g} '
                  +' '.join(f'{k}={v.detach().item():.4g}' for k,v in losses.items()),flush=True)
            report(step)
    if args.action=='pilot':
        print('B35_PILOT_COMPLETE — no files written; no checkpoint selected',flush=True)
        return
    # Create output only after full training, never overwrite existing run.
    need(not run.exists(),'unexpected output collision')
    run.mkdir(parents=True,exist_ok=False)
    ckpath=run/'checkpoint.pt'
    torch.save({'model':model.cpu().state_dict(),'branch':'B','from_checkpoint_sha256':SHA_CK,
                'variant':args.variant,'steps':args.steps,'lr':args.lr,
                'original_anchor_budget':34,'new_spectral_labels':128 if args.variant=='joint34plus128' else 0,
                'config':{'M_min':0.0,'M_max':1.493,'alpha_min':.001,'alpha_max':.999}},ckpath)
    manifest={'variant':args.variant,'training_steps':args.steps,'learning_rate':args.lr,'seed':SEED,
              'baseline_sha256':SHA_CK,'model_source_sha256':SHA_MODEL,'trainer_source_sha256':SHA_TRAIN,
              'data_source_sha256':sources,'partition_sha256':splits,'c11_validation_n':len(val),
              'c11_validation_excluded_from_new_pde_collocations':True,
              'v55_test_used_for':'coordinate overlap exclusion only; no labels or scores',
              'extra_spectral_supervision':128 if args.variant=='joint34plus128' else 0,
              'c11_modal_validation_n':len(val_modal_rows),'same_original_34_modal_labels':True,'original_34_vs_extra_weight':'50:50 within spectral loss',
              'loss_weights':WEIGHTS,'notes':'The C11 split is not an untouched blind test: prior B34 used C11 positions for PDE collocation.',
              'checkpoint_sha256':sha(ckpath),'history':snapshots}
    (run/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('B35_PRODUCTION_COMPLETE',run,'SHA',manifest['checkpoint_sha256'],flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['preflight','pilot','train','status'])
    p.add_argument('--variant',choices=['joint34','joint34plus128'],default='joint34')
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--lr',type=float,default=2e-5)
    args=p.parse_args()
    if args.action=='status':
        print('B35 OUTPUT DIR',OUT)
        for variant in ('joint34','joint34plus128'):
            for d in sorted(OUT.glob(variant+'_steps*_lr*')):
                m=d/'MANIFEST.json';print(d,'READY' if m.exists() and (d/'checkpoint.pt').exists() else 'INCOMPLETE')
        return
    if args.action=='preflight':
        a,val,extra,phys,sources,splits=prepare()
        print('B35_PREFLIGHT_PASS checkpoint/source verified, no TEST leakage')
        print('original B34 TRAIN',len(a),'C11 fixed validation',len(val),
              'additional TRAIN spectrum',len(extra),'PDE support',len(phys))
        for k in range(5):
            print('ALPHA_STRATUM',k,'validation',sum(stratum(r)==k for r in val),
                  'spectral_extra',sum(stratum(r)==k for r in extra))
        print('DATASET_FINGERPRINTS',splits)
        vm,_,_=load_validation_modes(val)
        print('C11_MODAL_VALIDATION_SUBSET',len(vm),'available (not optimized)')
        return
    train(args)

if __name__=='__main__':main()
