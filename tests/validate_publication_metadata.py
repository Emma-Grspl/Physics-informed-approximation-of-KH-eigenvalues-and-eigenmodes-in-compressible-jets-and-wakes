#!/usr/bin/env python3
"""Fast metadata-only checks for active publication artifacts.

No checkpoint payload is loaded and no scientific module is imported.
"""
from __future__ import annotations
import csv, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read_csv(rel):
    with (ROOT / rel).open(newline='', encoding='utf-8') as f: return list(csv.DictReader(f))

def main():
    ck = json.loads((ROOT/'code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json').read_text())
    expected = {'A27': {12345,23456,34567}, 'B46': {12345,34567,54321}, 'B50': {12345,34567,54321}}
    got = {m:set() for m in expected}
    for row in ck:
        if row.get('model') in got: got[row['model']].add(int(row['seed']))
    assert got == expected, (got, expected)
    t01 = read_csv('assets_article/generated/Tables/T01_MODEL_REGISTRY.csv')
    for row in t01:
        assert set(map(int,row['seeds'].split(';'))) == expected[row['model']], row
    shoot = read_csv('results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL/POINTWISE.csv')
    assert len({(r['branch'],r['sample_id']) for r in shoot}) == 2000
    assert len(shoot) == 27000
    physical = read_csv('results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL/PHYSICAL_ATTEMPTS.csv')
    assert len(physical) == 26055
    aliases = read_csv('results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL/ALIAS_MAP.csv')
    assert len(aliases) - len(physical) == 945
    text = '\n'.join((ROOT/'assets_article/figure_generation'/name).read_text() for name in ['generate_F01_F02.py','generate_F03_F04_F05.py','generate_F06_F07_F08.py','generate_final_assets.py'])
    assert '/Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE' not in text
    print(json.dumps({'status':'PASS','canonical_seeds':{k:sorted(v) for k,v in got.items()},'p2_shooting':{'unique_coordinates':2000,'logical_rows':27000,'physical_rows':26055,'exact_aliases':945},'hardcoded_generator_root':False}, indent=2))

if __name__ == '__main__': main()
