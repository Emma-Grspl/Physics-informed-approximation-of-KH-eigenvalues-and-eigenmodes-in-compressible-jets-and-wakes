#!/usr/bin/env python3
"""Synthetic orchestration test. Never loads checkpoints or invokes a neural model."""
import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import predict as m


def run(reference):
    m.verify(reference/'MANIFEST.json',m.REFERENCE_SHA)
    models=m.read(m.HERE/'CHECKPOINTS.json')
    query=m.coords()
    sc=m.scorers()
    spec={int(r['sample_id']):r for r in m.rows(reference/'SPECTRUM_CERTIFIED.csv')}
    data={}
    # Test the scorer on certified-reference fields and on deliberately invalid outputs.
    for b in 'AB':
        with np.load(reference/f'MODES_{b}_1000.npz',allow_pickle=False) as z:
            data[b]={k:z[k].copy() for k in z.files}
        z=data[b]
        for i in [0,1,100,999]:
            sid=int(z['sample_id'][i]);r=spec[sid]
            p=z['p_real'][i]+1j*z['p_imag'][i]
            q=z['q_real'][i]+1j*z['q_imag'][i]
            c=complex(float(r['cr']),float(r['ci']))
            v=m.score_one(c,(2-3j)*p,(2-3j)*q,(c.real,c.imag,p,q),float(r['alpha']),sc)
            assert v['spectral'] and v['ad_joint'] and v['ad_q_rel']<1e-12
    with tempfile.TemporaryDirectory(prefix='p2_synthetic_scoring_') as name:
        out=Path(name)
        (out/'chunks').mkdir()
        m.csvwrite(out/'QUERY_COORDINATES.csv',query)
        baseline=m.imp(m.HERE/'baseline_original.py','p2_fixture_baseline')
        train={model:[[(1,0.,.01,.5,.1),(2,1.,.1,.7,.2)]]*(1 if model=='A27' else 2) for model in baseline.SPECS}
        initial=m.baseline_predictions(train,query,baseline)
        m.csvwrite(out/'INITIALIZATIONS.csv',initial)
        plan=dict(stage=str(out/'UNAVAILABLE_TEST_STAGE'),reference=str(reference),models=models,reference_artifacts=m.read(reference/'MANIFEST.json')['artifacts'],protocol_sha256=m.sha(m.HERE/'PROTOCOL.json'))
        m.write(out/'PLAN.json',plan)
        ph=m.sha(out/'PLAN.json')
        m.write(out/'SMOKE_PASS.json',dict(status='ALL_NINE_MODELS_HISTORICAL_REPLAY_PASS',plan_sha256=ph,worker_sha256=m.sha(m.__file__),test_fixture=True))
        shared={}
        for i,rec in enumerate(models):
            d=out/'chunks'/f'{i:03d}';d.mkdir()
            b=rec['branch'];z=data[b]
            selected=[r for r in query if r['branch']==b]
            cr=np.array([float(spec[int(s)]['cr']) for s in z['sample_id']])
            ci=np.array([float(spec[int(s)]['ci']) for s in z['sample_id']])
            pp=z['p_real']+1j*z['p_imag'];qq=z['q_real']+1j*z['q_imag']
            if i==0:
                cr=cr.copy();ci=ci.copy();pp=pp.copy();qq=qq.copy()
                cr[0]+=.02
                cr[1]=ci[1]=np.nan;pp[1]=np.nan+1j*np.nan;qq[1]=np.nan+1j*np.nan
            diagnostics=[dict(sample_id=x['sample_id'],Mach=x['Mach'],alpha=x['alpha'],expert=int(b=='B' and x['alpha']>.1),status='PREDICTION_ERROR' if i==0 and j==1 else 'PREDICTED',error='INJECTED_TEST_FAILURE' if i==0 and j==1 else None,predict_total_s=.001) for j,x in enumerate(selected)]
            path=d/'PREDICTIONS.npz'
            if i!=0 and b in shared:
                os.link(shared[b],path)
            else:
                np.savez_compressed(path,sample_id=z['sample_id'],xy=np.array([[x['Mach'],x['alpha']] for x in selected]),y=m.Y,cr=cr,ci=ci,p_real=pp.real,p_imag=pp.imag,q_real=qq.real,q_imag=qq.imag,expert=np.array([x['expert'] for x in diagnostics]))
                if i!=0:shared[b]=path
            m.write(d/'RESULT.json',dict(status='P2_DIRECT_OUTPUT_COMPLETE',task=i,model=rec,plan_sha256=ph,worker_sha256=m.sha(m.__file__),predictions_sha256=m.sha(path),n=1000,counts=dict(Counter(x['status'] for x in diagnostics)),state_before_sha256='TEST_UNCHANGED',state_after_sha256='TEST_UNCHANGED',diagnostics=diagnostics,reference_labels_read=False,training_updates=0,new_shooting=0,test_fixture=True))
        # A committed chunk with altered metadata is rejected before scoring.
        x=m.read(out/'chunks/000/RESULT.json');x['task']=100
        bad=out/'chunks/000/RESULT.json';before=bad.read_bytes();bad.write_text(json.dumps(x))
        try:
            m.validate_chunk(out,plan,ph,0)
        except RuntimeError:
            pass
        else:
            raise AssertionError('tampered chunk was accepted')
        bad.write_bytes(before)
        original=m.getplan
        # The test supplies synthetic inputs; real checkpoint/release preflight is exercised on Jean Zay.
        m.getplan=lambda unused:(plan,ph)
        try:
            m.report(out)
        finally:
            m.getplan=original
        final=m.read(out/'FINAL/MANIFEST.json')
        assert final['n_direct']==9000 and final['n_prediction_errors']==1
        assert (out/'NUMERICAL_FREEZE.json').is_file()
        points=m.rows(out/'FINAL/POINTWISE.csv')
        assert len(points)==9000 and len({(x['model'],x['seed'],x['sample_id']) for x in points})==9000
        assert points[0]['spectral']=='False' and points[0]['joint']=='False'
        assert points[1]['inference_status']=='PREDICTION_ERROR' and points[1]['joint']=='False'
        assert all(int(x['n'])==1000 for x in m.rows(out/'FINAL/SUMMARY.csv'))
        assert len(m.rows(out/'FINAL/NEURAL_INITIALIZATIONS.csv'))==9000
        assert len(m.rows(out/'FINAL/BASELINE_SPECTRAL.csv'))==6000
        assert len(m.rows(out/'FINAL/PAIRED_RAW_SPECTRAL.csv'))==18
        for key,h in final['artifacts'].items():m.verify(out/'FINAL'/key,h)
        print('SYNTHETIC_9000_ROW_SCORING_TEST_PASS INVALID_OUTPUTS_RETAINED NO_NEURAL_INFERENCE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',required=True,type=Path)
    args=p.parse_args()
    run(args.reference)
