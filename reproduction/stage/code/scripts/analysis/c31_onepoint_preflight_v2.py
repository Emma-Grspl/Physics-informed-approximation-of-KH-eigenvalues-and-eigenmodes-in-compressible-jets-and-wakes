#!/usr/bin/env python3
"""C31-V2: strict read-only integrity checks for A42 and projected B34."""
import sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c31_onepoint_common_v2 import preflight

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--branch',choices=('A','B','both'),default='both')
    args=ap.parse_args()
    for br in ('A','B') if args.branch=='both' else (args.branch,):
        print(json.dumps(preflight(br),indent=2))
    print('C31_ONEPOINT_B34_V2_PREFLIGHT_PASS')
if __name__=='__main__': main()
