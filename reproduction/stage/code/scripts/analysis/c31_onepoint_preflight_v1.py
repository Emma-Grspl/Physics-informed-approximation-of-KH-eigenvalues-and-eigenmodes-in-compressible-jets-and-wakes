#!/usr/bin/env python3
"""Read-only preflight for two frozen branches, no inference/shooting."""
import sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c31_onepoint_common_v1 import preflight

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--branch',choices=('A','B','both'),default='both');ap.add_argument('--b-seed',type=int,default=12345);args=ap.parse_args()
 for br in ('A','B') if args.branch=='both' else (args.branch,):
  print(json.dumps(preflight(br,12345 if br=='A' else args.b_seed),indent=2))
 print('C31_ONEPOINT_PREFLIGHT_PASS')
if __name__=='__main__': main()
