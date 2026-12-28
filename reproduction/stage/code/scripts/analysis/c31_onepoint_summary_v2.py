#!/usr/bin/env python3
"""Read-only overview; keeps failed shooting attempts visible."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
DIR=ROOT/'results/analysis/C31_onepoint_B34_projected_v2'

def main():
    found=0
    for p in sorted(DIR.glob('*_M0600_a0650.json')):
        d=json.loads(p.read_text());found+=1
        print('\n==========',d['branch'],'seed',d['seed'],'==========')
        print('Checkpoint SHA256:',d['checkpoint_sha256'])
        print('Convention:', d.get('output_convention','unspecified'))
        for name,method in d['methods'].items():
            if name=='PINN':
                met=method['accuracy']
                print(f"PINN: spectral latency p50 {1e3*method['spectrum_time_p50_s']:.5g} ms; full eigenpair p50 {1e3*method['full_time_p50_s']:.5g} ms; spectral rel {100*met['spectral_rel_error']:.5g}%; modal L2 {100*met['modal_phase_rel_l2']:.5g}%")
                if d['branch']=='B':
                    print('  B34 raw ci:',method.get('ci_raw'),'projected:',method.get('ci_projected'),'clipped:',method.get('ci_was_clipped'))
            else:
                trials=method['trials'];ok=[x for x in trials if x.get('target_eigenpair_match')]
                t=[x['end_to_end_time_s'] for x in trials]
                print(name,':',len(ok),'target-matching/',len(trials),'trials; measured seconds:', [round(x,4) for x in t])
                for i,x in enumerate(trials):
                    if not x['target_eigenpair_match']:
                        print(f"  attempt {i}: {x['reason']}, numerical={x['success']}, seed_ci={x['seed_ci']:.6g}")
    if not found:
        print('No completed reports yet. Use C31_ONEPOINT_CHECK_v2.sh for Slurm status.')
if __name__=='__main__':main()
