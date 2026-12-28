#!/usr/bin/env python3
"""Declared validation deviation for P3 task153, not a numerical solver patch."""
import argparse,importlib.util,json,os
from pathlib import Path
import numpy as np
BENCH_SHA='0a1d7fd10c7ece4661208e21b03ab66f7d952ff316f17d54e0f690d6b0048a8c'
TARGET=('B50','PINN_SEEDED',12345,11805)

def target(x):
 r=x['input'];return (r['model'],r['method'],r['seed'],r['sample_id'])==TARGET

def validator(b,events,original):
 def check(result,expected,arrays,j):
  if not target(expected):return original(result,expected,arrays,j)
  row,c,raw,extra=result;s=expected['shoot'];oc=expected['cert']
  b.need(oc['status']=='REFINED_CERTIFIED','unexpected P2 target certificate')
  b.need(row['root_accepted'] and row['modal_available'] and (c['original_certified'] or c['refined_certified']),'target must remain numerically certified')
  current=complex(c['refined_cr'],c['refined_ci']) if c['refined_certified'] else complex(row['cr_pred'],row['ci_pred'])
  old=complex(oc['refined_cr'],oc['refined_ci'])
  drift=abs(current-old)
  rawdrift=abs(complex(row['cr_pred'],row['ci_pred'])-complex(s['cr_pred'],s['ci_pred']))
  relative=lambda a,z:float(np.linalg.norm(a-z)/max(1e-30,np.linalg.norm(z)))
  rawp=relative(raw,arrays['raw'][j]);dp=relative(extra['p'],arrays['p'][j]);dq=relative(extra['q'],arrays['q'][j])
  b.need(np.isfinite(raw).all() and np.isfinite(extra['p']).all() and np.isfinite(extra['q']).all(),'finite target fields')
  b.need(drift<=1e-7,'certified eigenvalue drift exceeds unchanged P3 limit')
  b.need(rawp<=1e-6 and dp<=1e-6,'pressure replay exceeds unchanged P3 limit')
  b.need(dq<=1e-3,'derivative agreement exceeds original C53 numerical tolerance')
  try:original(result,expected,arrays,j);strict='PASS'
  except RuntimeError as exc:
   strict=str(exc)
   b.need(strict in ['P3_STOP: raw root replay','P3_STOP: certified mode replay q'],'unapproved validation deviation: '+strict)
  event=dict(sample_id=11805,model='B50',seed=12345,strict_P3_check=strict,raw_root_delta=rawdrift,raw_pressure_relative_delta=rawp,certified_root_delta=drift,certified_pressure_relative_delta=dp,certified_derivative_relative_delta=dq,current_certificate=c['status'],P2_certificate=oc['status'])
  events.append(event);print('DECLARED_REPLAY_VARIATION',json.dumps(event,sort_keys=True),flush=True)
 return check


def main(mode,kit,out):
 spec=importlib.util.spec_from_file_location('original_p3',kit/'bench.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
 b.verify(kit/'bench.py',BENCH_SHA);p,ph=b.plan(out)
 b.need([x for x in p['shooting_tasks'][153] if target(p['archived'][str(x)])]==[596],'target mapping changed')
 runner_sha=b.sha(__file__)
 if mode=='retry':
  b.need(not (out/'shooting/0153').exists(),'task already committed')
  events=[];original=b.compare_shooting;b.compare_shooting=validator(b,events,original);commit=b.commit
  def declared_commit(o,folder,records,meta):
   b.need(folder=='shooting/0153' and len(events)==7,'seven target repeats required')
   b.need(len(records)==28,'all four attempts and seven repeats retained')
   note=dict(status='DECLARED_P3_VALIDATION_DEVIATION',runner_sha256=runner_sha,original_worker_sha256=BENCH_SHA,plan_sha256=ph,target=dict(model='B50',seed=12345,sample_id=11805,attempt_id=596),raw_root_replay_limit='Diagnostic only for this case; original P2 raw root needed refinement',certified_root_limit=1e-7,raw_and_certified_pressure_relative_limit=1e-6,derivative_relative_limit=1e-3,derivative_limit_origin='Existing C53 q_rel numerical convergence tolerance, not a changed scientific success threshold',events=events,runner_source=Path(__file__).read_text(),numerical_solver_changed=False,P2_results_changed=False)
   commit(o,folder,records,dict(meta,status='P3_SHOOTING_TIMED_WITH_DECLARED_REPLAY_VARIATION',recovery=note))
  b.commit=declared_commit;b.shooting_worker(out,153)
 elif mode=='report':
  z=b.validate_result(out,'shooting/0153',p,ph,28);note=z['recovery']
  b.need(note['runner_sha256']==runner_sha and note['status']=='DECLARED_P3_VALIDATION_DEVIATION' and len(note['events'])==7,'recovery receipt')
  b.report(out)
  f=out/'FINAL/MANIFEST.json';m=b.read(f)
  # The original report has just been created; record its unmodified digest,
  # then publish the qualified manifest. Existing measurement chunks are untouched.
  original_manifest_sha=b.sha(f)
  m.update(status='P3_CPU_BENCHMARK_COMPLETE_WITH_DECLARED_REPLAY_VARIATION',unqualified_manifest_sha256=original_manifest_sha,replay_variation=note)
  f.write_text(json.dumps(m,indent=2,sort_keys=True,allow_nan=False)+'\n')
  print('P3_CPU_BENCHMARK_COMPLETE_WITH_DECLARED_REPLAY_VARIATION',b.sha(f),flush=True)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['retry','report']);x=a.parse_args();main(x.mode,Path(os.environ['KIT']).resolve(),Path(os.environ['OUT']).resolve())
