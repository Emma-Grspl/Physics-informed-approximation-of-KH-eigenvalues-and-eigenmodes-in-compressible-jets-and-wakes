#!/usr/bin/env python3
"""Read-only V2 rescue preflight; require all 76 original verified refs untouched."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from a42test_common_v1 import frozen,table,disjoint,require,sha
from a42test_rescue_common_v2 import FAILED_IDS,ORIGINAL_CLASSICAL,RESCUE_CLASSICAL,RESCUE_OUT

def main():
    f,pre=frozen();d=table();disjoint(d)
    require(tuple(FAILED_IDS)==(3,5,27,29),'Unexpected failed ID list')
    statuses={}
    for i in range(80):
        j=ORIGINAL_CLASSICAL/'diagnostics'/f'A42TEST_{i:03d}.json'
        p=ORIGINAL_CLASSICAL/'modes'/f'A42TEST_{i:03d}.npz'
        require(j.is_file(),f'Missing original diagnostic {i}')
        rec=json.loads(j.read_text());statuses[i]=rec.get('status')
        if i in FAILED_IDS:
            require(statuses[i]=='INSUFFICIENT_REPEATED_CONVERGENCE',f'Unexpected old failed status {i}')
            require(not p.exists(),f'Unexpected original mode for {i}')
        else:
            require(statuses[i]=='VERIFIED_NUMERICAL' and p.is_file(),f'Original success damaged at {i}')
    for path in (RESCUE_CLASSICAL/'audit.json',RESCUE_OUT/'pointwise.csv',RESCUE_OUT/'acceptance.json'):
        require(not path.exists(),f'Existing V2 downstream result: {path}')
    print(json.dumps({'preflight':'PASS','checkpoint_sha256':f['checkpoint_sha256'],
        'original_verified':76,'v2_rescue_ids':list(FAILED_IDS),'sample_sha256':sha(ROOT/'assets/tests/A42_offgrid_v1/A42_OFFGRID_80_PRECOMMITTED.csv')},indent=2))
if __name__=='__main__':main()
