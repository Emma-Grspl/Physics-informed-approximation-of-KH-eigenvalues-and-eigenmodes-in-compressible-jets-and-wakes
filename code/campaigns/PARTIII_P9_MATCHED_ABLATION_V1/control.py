#!/usr/bin/env python3
import argparse
from common import *
a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','pilot-gate','train-gate','status']);a.add_argument('--out',type=Path,required=True);a.add_argument('--prep',type=Path,required=True);x=a.parse_args()
kitcheck();prepcheck(x.prep)
if x.mode=='prepare':
    need(not x.out.exists(),'run exists')
    x.out.mkdir();(x.out/'logs').mkdir();(x.out/'pilot').mkdir();(x.out/'train').mkdir()
    wr(x.out/'RUN_BINDINGS.json',dict(protocol_sha256=sha(HERE/'PROTOCOL.json'),kit_sha256=sha(HERE/'SHA256SUMS'),prep_manifest_sha256=PREP_SHA))
    print('P9_PREP_SEAL_PASS',PREP_SHA)
else:
    j=js(x.out/'RUN_BINDINGS.json');need(j==dict(protocol_sha256=sha(HERE/'PROTOCOL.json'),kit_sha256=sha(HERE/'SHA256SUMS'),prep_manifest_sha256=PREP_SHA),'run binding')
    if x.mode=='pilot-gate':freeze_train(x.out,True)
    elif x.mode=='train-gate':freeze_train(x.out)
    else:
        for pilot,ids in [(True,protocol()['pilot']['tasks']),(False,list(range(9)))]:
            found=[i for i in ids if (taskdir(x.out,pilot,i)/'RESULT.json').is_file()]
            print('PILOT' if pilot else 'FULL',len(found),'/',len(ids),'MISSING',sorted(set(ids)-set(found)))
            if len(found)==len(ids):
                for i in ids:
                    j=verify_task(x.out,pilot,i)
                    if pilot:
                        print('PILOT_LINEAR_EXTRAPOLATION_HOURS',j['record']['model'],round(sum(v['elapsed_s'] for v in j['expert_results'])*protocol()['steps_per_expert_per_arm']/protocol()['pilot']['steps_per_expert_per_arm']/3600,3),'not a measured full runtime')
                        for v in j['expert_results']:print('PILOT_RESULT',j['record']['model'],v['expert'],v['arm'],v['completed_steps'],v['initial_loss'],v['last_loss'],v['elapsed_s'])
        if (x.out/'FINAL/MANIFEST.json').is_file():
            m=js(x.out/'FINAL/MANIFEST.json')
            for n,h in m['artifacts'].items():ck(x.out/'FINAL'/n,h)
            print('FINAL_ARTIFACTS_PASS',len(m['artifacts']));print(json.dumps({k:v for k,v in m.items() if k!='artifacts'},indent=2))
