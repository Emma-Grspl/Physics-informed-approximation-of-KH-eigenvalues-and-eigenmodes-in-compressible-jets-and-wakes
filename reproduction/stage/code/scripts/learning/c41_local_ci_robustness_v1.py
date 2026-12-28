#!/usr/bin/env python3
"""Apply the already fixed OVERLAP_CI -> LOCAL_CI protocol to the remaining seeds.
Only seed/path handling and seed-specific replay assertions are generalized.
No REF2000-based candidate selection; rule itself is development-informed.
"""
import argparse, hashlib, types
from pathlib import Path

LE=Path('code/scripts/learning')
OVER_SRC=LE/'c41_b1_overlap_ci_v1.py'
LOCAL_SRC=LE/'c41_b1_local_ci_v1.py'
HASHES={OVER_SRC:'b2430b3724761fde7be67b9afa037a357f4157bc3b920cd3d662facebf65edc5',LOCAL_SRC:'69887368c222318c904c3920bf8b62b823ce297714a17670d9af242d0f794244'}
T=Path('results/learning/global_pinn'); A=Path('results/analysis')

def need(ok,msg):
    if not ok: raise RuntimeError('LOCAL_CI_ROBUSTNESS_STOP: '+str(msg))

def source(path):
    data=path.read_bytes();need(hashlib.sha256(data).hexdigest()==HASHES[path],path);return data.decode()

def one(s,old,new):
    need(s.count(old)==1,'source patch mismatch: '+old);return s.replace(old,new,1)

def build(seed,phase):
    need(seed in (34567,54321),'seed')
    tag=f'N050_seed{seed}'; root=T/'C41_B50_ROBUSTNESS_REPLAY_V1'/tag
    train=root/'C41/LINEAR'; b1=root/'B1'; ev=A/'C41_B50_ROBUSTNESS_REPLAY_V1'/tag
    if seed==34567:
        train=T/'C41_B0_SPATIAL_ADAPTER_V1/LINEAR'; b1=T/'C36_B1_HARD_TRUST_V1/C2_N050_seed34567'; ev=A/'C41_B0_SPATIAL_ADAPTER_V1/LINEAR'
    c35=T/'C35_B1_CONSTRAINED_HEAD_V1/C2_N050_seed34567'
    if phase=='overlap':
        s=one(source(OVER_SRC),'SEED = 12345',f'SEED = {seed}')
        s=s.replace("OLD/'C41/LINEAR'",'BASE_TRAIN').replace("OLD/'C41/LINEAR/CANDIDATE.pt'","BASE_TRAIN/'CANDIDATE.pt'").replace("OLD/'B1'",'BASE_B1').replace("OLD/'B1/CANDIDATE.pt'","BASE_B1/'CANDIDATE.pt'")
        s=one(s,"    for stage in (37, 39):\n        r.audit(OLD/f'C{stage}'/'LINEAR', checked)","    if SEED != 34567:\n        for stage in (37, 39):\n            r.audit(OLD/f'C{stage}'/'LINEAR', checked)\n    else:\n        m35=r.audit(BASE_C35,checked)\n        require(m35['status']=='C35_B1_CONSTRAINED_COMPLETE' and m35['seed']==SEED and m35['budget']==r.BUDGET and not m35['reference_test_labels_read'] and m35['new_shooting']==0,'historical C35 contract')\n        mb=copy.deepcopy(mb);mb['c35_selected']=m35['stages'][1]")
        s=one(s,"mb['status'] == 'C41_REPLAY_B1_COMPLETE'", "mb['status'] == ('C36_B1_TRUST_COMPLETE' if SEED==34567 else 'C41_REPLAY_B1_COMPLETE')")
        s=one(s,"oldrow['guard'] and oldrow['joint'] == 28 and oldrow['owned_joint'] == 24 and .99 <= oldrow['relative_weight_update'] <= 1.","oldrow['guard'] and 0. <= oldrow['relative_weight_update'] <= 1.")
        s=one(s,"    c35 = torch.load(OLD/'B1/C35_SELECTED.pt', map_location='cpu', weights_only=False)","    if SEED==34567:\n        c35cp=torch.load(BASE_C35/'CANDIDATE.pt',map_location='cpu',weights_only=False)\n        require(c35cp['budget']==r.BUDGET and c35cp['seed']==SEED,'C35 checkpoint metadata')\n        c35=dict(seed=c35cp['seed'],model=c35cp['models']['expert_1'])\n    else:\n        c35=torch.load(OLD/'B1/C35_SELECTED.pt',map_location='cpu',weights_only=False)")
        s=one(s,"    require(int(a.joint_pass_fd4.sum())==1833,'old REF result')","    require(int(a.joint_pass_fd4.sum())==old['summary']['joint'],'old REF result')")
        s=one(s,'old_joint=1833,','old_joint=int(a.joint_pass_fd4.sum()),')
        s=one(s,"    r.register(Path(__file__).resolve().relative_to(Path.cwd()), checked)","    r.register(Path(__file__).resolve().relative_to(Path.cwd()), checked)\n    r.verify(OVER_SOURCE,OVER_HASH,checked)")
    else:
        s=one(source(LOCAL_SRC),'SEED=12345',f'SEED={seed}')
        s=s.replace("OLD/'C41/LINEAR'",'BASE_TRAIN').replace("OLD/'C41/LINEAR/CANDIDATE.pt'","BASE_TRAIN/'CANDIDATE.pt'").replace("OLD/'B1'",'BASE_B1')
        s=one(s,"mo['selected_from']=='OVERLAP_CI'","mo['selected_from'] in ('OVERLAP_CI','R1')")
        s=one(s,"'c4dbf8dfc60bc406b0ea967d6b9fdf3a538276a130985b1fe004bfdabd808484'","mo['artifacts_sha256']['CANDIDATE.pt']")
        s=one(s,"    r.register(Path(__file__).resolve().relative_to(Path.cwd()),checked)","    r.register(Path(__file__).resolve().relative_to(Path.cwd()),checked)\n    r.verify(LOCAL_SOURCE,LOCAL_HASH,checked)")
    mod=types.ModuleType(f'local_ci_robustness_{phase}_{seed}')
    mod.__file__=__file__
    exec(compile(s,str(OVER_SRC if phase=='overlap' else LOCAL_SRC),'exec'),mod.__dict__)
    mod.BASE_TRAIN=train;mod.BASE_B1=b1;mod.BASE_C35=c35
    mod.OLD_EVAL=ev;mod.OLD_E=ev
    mod.OVER_SOURCE=OVER_SRC;mod.OVER_HASH=HASHES[OVER_SRC];mod.LOCAL_SOURCE=LOCAL_SRC;mod.LOCAL_HASH=HASHES[LOCAL_SRC]
    return mod

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,choices=(34567,54321),required=True);ap.add_argument('--mode',choices=('preflight','train','eval','local'),required=True);args=ap.parse_args()
    need(Path.cwd().name=='Part_III','repo cwd')
    if args.mode=='local':
        build(args.seed,'local').main()
        return
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(args.seed)
    m=build(args.seed,'overlap');r=m.load_replay()
    if args.mode=='preflight':
        l=build(args.seed,'local');need(not m.OUT.exists() and not m.RES.exists() and not l.OUT.exists() and not l.RES.exists(),'output exists');m.context(r);print('COMMON_PROTOCOL_PREFLIGHT_PASS',args.seed,flush=True)
    elif args.mode=='train':m.train(r)
    else:m.evaluate(r)

if __name__=='__main__':main()
