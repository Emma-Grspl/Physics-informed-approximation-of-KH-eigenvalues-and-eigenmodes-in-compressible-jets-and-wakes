import csv, hashlib, json, os, shutil, tempfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PREP_SHA='c7dae86b8689dac379454dbed43208a07c745b617d5bfd0aa3ce97801a33f3bf'
P2_PLAN_SHA='a940ab2e7d42749d974c28ad1c7e4ef2c5dad2fbb10100a2667ed23787bc60ec'
QUERY_SHA='b710c866888bf2314d92120079c12b4260a0f948ea85552b217a43a19644bba8'
REF_SHA='90001970822b0ebd88f86546d2193a11455013aecbfc15137f9ae6acf46b4922'
DIRECT_SHA='d6fd4fc4d2be2596ce1fc158cb4d16a099baaea43b2dd6c37da8795e7c9bcaa7'
Y=np.linspace(-15.,15.,751)
EXPECT={'A27':(27,27,0),'B46':(46,25,28),'B50':(50,29,30)}
ARMS=('DATA_ONLY','PINN')
def need(x,m):
    if not bool(x):raise RuntimeError('P9_STOP: '+str(m))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def ck(p,h):
    need(Path(p).is_file() and sha(p)==h,'SHA '+str(p));return Path(p)
def js(p):return json.loads(Path(p).read_text())
def wr(p,j):
    with Path(p).open('x') as f:json.dump(j,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def csvwr(p,data):
    need(bool(data),'empty CSV '+str(p))
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def protocol():
    return js(HERE/'PROTOCOL.json')
def kitcheck():
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);ck(HERE/n,h)
    return sha(HERE/'SHA256SUMS')
def prepcheck(prep):
    ck(prep/'MANIFEST.json',PREP_SHA);m=js(prep/'MANIFEST.json')
    need(m['status']=='P9_PREP_INPUTS_PASS' and m['p2_geometry_overlap_rounded12']==0 and not m['p2_reference_labels_read'],'prep scope')
    for n,h in m['artifacts'].items():ck(prep/n,h)
    for model,(n,n0,n1) in EXPECT.items():
        z=npz(prep/(model+'.npz'))
        need(len(z['anchor_id'])==n and int(z['local_0'].sum())==n0 and int(z['local_1'].sum())==n1,'anchors '+model)
        need(z['p_real'].shape==z['p_imag'].shape==(n,751) and np.array_equal(z['y'],Y),'anchor fields '+model)
        need(np.isfinite(z['p_real']).all() and np.isfinite(z['p_imag']).all(),'finite anchors')
    return m
def taskdir(out,pilot,task):return out/('pilot' if pilot else 'train')/('%03d'%task)
def verify_task(out,pilot,task):
    p=protocol();d=taskdir(out,pilot,task);j=js(d/'RESULT.json')
    need(j['status']==('P9_PILOT_TASK_PASS' if pilot else 'P9_TRAIN_TASK_PASS') and j['task']==task and j['record']==p['models'][task],'task identity')
    need(j['protocol_sha256']==sha(HERE/'PROTOCOL.json') and j['kit_sha256']==sha(HERE/'SHA256SUMS') and j['prep_manifest_sha256']==PREP_SHA,'task binding')
    need(j['historical_weights_loaded'] is False and j['p2_reference_labels_read'] is False,'training scope')
    expected_steps=p['pilot']['steps_per_expert_per_arm'] if pilot else p['steps_per_expert_per_arm']
    ex=1 if j['record']['model']=='A27' else 2
    stems={f'{a}_E{e}' for a in ARMS for e in range(ex)}
    expected_files={v+'_HISTORY.csv' for v in stems}|(set() if pilot else {v+'.pt' for v in stems})
    need(set(j['artifacts'])==expected_files and {v.name for v in d.iterdir()}==expected_files|{'RESULT.json'},'task artifact set')
    for n,h in j['artifacts'].items():ck(d/n,h)
    need(len(j['expert_results'])==2*ex,'expert results')
    for e in range(ex):
        r=[v for v in j['expert_results'] if v['expert']==e]
        need({v['arm'] for v in r}==set(ARMS) and len(r)==2 and len({v['initial_state_sha256'] for v in r})==1,'matched initialization')
        need(all(v['completed_steps']==expected_steps and v['initial_state_sha256']!=v['final_state_sha256'] and v['finite'] for v in r),'steps/gate')
    return j
def freeze_train(out,pilot=False):
    p=protocol();inds=p['pilot']['tasks'] if pilot else list(range(9))
    allj=[verify_task(out,pilot,i) for i in inds]
    name='PILOT_GATE.json' if pilot else 'TRAIN_FREEZE.json'
    j=dict(status='P9_PILOT_GATE_PASS' if pilot else 'P9_ALL_TRAINING_FROZEN',protocol_sha256=sha(HERE/'PROTOCOL.json'),kit_sha256=sha(HERE/'SHA256SUMS'),prep_manifest_sha256=PREP_SHA,tasks={str(i):sha(taskdir(out,pilot,i)/'RESULT.json') for i in inds},n_pairs=len(inds),n_arms=2*len(inds),n_expert_trainings=sum(len(v['expert_results']) for v in allj),p2_reference_labels_read=False)
    if (out/name).exists():need(js(out/name)==j,'existing freeze mismatch')
    else:wr(out/name,j)
    print(j['status'],len(inds),j['n_arms'],j['n_expert_trainings'],sha(out/name),flush=True)
    return j
def newdir(parent,prefix):
    parent.mkdir(parents=True,exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix,dir=parent))
def commit(tmp,d):
    need(not d.exists(),'destination exists '+str(d));tmp.rename(d)
