#!/usr/bin/env python3
import csv,hashlib,json
from collections import Counter
from pathlib import Path
R=Path(__file__).resolve().parent
F=R/'FROZEN'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
m=json.loads((F/'MANIFEST.json').read_text())
assert m['status']=='GEOMETRY_PRECOMMITTED_NO_SOLVE'
for n,h in m['input_sha256'].items(): assert sha(R/n)==h,n
for n,h in m['artifacts'].items():assert sha(F/n)==h,n
r=read(F/'ALL_COORDINATES.csv');p=read(F/'PRIMARY.csv');s=read(F/'RESERVE.csv')
assert len(r)==2400 and len(p)==2000 and len(s)==400
assert len({x['sample_id'] for x in r})==len(r)
assert len({(float(x['Mach']),float(x['alpha'])) for x in r})==len(r)
assert p==[x for x in r if x['role']=='PRIMARY'] and s==[x for x in r if x['role']=='RESERVE']
assert Counter((x['branch'],x['role']) for x in r)=={('A','PRIMARY'):1000,('B','PRIMARY'):1000,('A','RESERVE'):200,('B','RESERVE'):200}
assert all(float(x['min_historical_distance'])>=.001 for x in r)
ex={(float(x['Mach']),float(x['alpha'])) for x in read(R/'EXCLUSION.csv')}
assert len(ex)==23865 and not ex.intersection((float(x['Mach']),float(x['alpha'])) for x in r)
for b in 'AB':
 a=[x for x in r if x['branch']==b];assert [int(x['order']) for x in a]==list(range(1200));assert all(int(x['sobol_index'])<int(y['sobol_index']) for x,y in zip(a,a[1:]))
print('GEOMETRY_SHA_AND_STRUCTURE_PASS 2400')
print('PRIMARY 2000 RESERVE 400 EXCLUSION 23865')
print('MANIFEST_SHA256',sha(F/'MANIFEST.json'))
