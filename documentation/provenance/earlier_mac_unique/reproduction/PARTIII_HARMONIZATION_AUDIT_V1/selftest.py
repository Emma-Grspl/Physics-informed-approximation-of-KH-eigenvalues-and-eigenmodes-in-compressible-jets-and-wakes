import csv, io, json, pathlib, tempfile, tarfile, zipfile
import audit as a

def run():
 with tempfile.TemporaryDirectory() as d:
  d=pathlib.Path(d)
  with zipfile.ZipFile(d/'evidence.zip','w') as z:
   c=a.Collector(d,z,{'a'*64:['release:checkpoint.pt']})
   def rec(path,data,source='release'):
    c.record(source,path,len(data),a.sha(data),lambda:io.BytesIO(data))
   rec('assets/anchors/TRAIN_A.csv',b'Mach,alpha,branch\n0.1,0.2,A\n0.10,0.20,A\n0.4,0.5,A\n')
   rec('TEST_A.csv',b'Mach,alpha,branch\n0.1,0.2,A\n0.6,0.7,A\n')
   rec('code/model.py',b'class Model:\n    def train(self):\n        optimizer = AdamW(lr=0.01)\n')
   rec('MANIFEST.json',json.dumps({'parent_sha256':'a'*64,'branch':'A'}).encode())
   rec('C54_FINAL_SCORING_V2/POINTWISE.csv',b'method,branch,budget,seed,pipeline,sample_id,fd4_exactref_joint,p_rel\nDIRECT,A,27,12345,direct,1,true,0.05\nDIRECT,A,27,12345,direct,2,false,0.5\n')
   rec('train.out',b'BEGIN\nTRAIN_PASS\nEND\n')
   t=io.BytesIO()
   with tarfile.open(fileobj=t,mode='w:gz') as f:
    q=b'rtol=1e-10\n'; m=tarfile.TarInfo('solver.py');m.size=len(q);f.addfile(m,io.BytesIO(q))
   rec('sources.tar.gz',t.getvalue(),'historical')
   if a.np is not None:
    b=io.BytesIO();a.np.savez(b,Mach=a.np.array([.1,.2]),alpha=a.np.array([.2,.3]),p=a.np.ones((2,3)));rec('TRAIN_A_MODES.npz',b.getvalue())
   s=c.finish(); assert not c.errors,c.errors; assert s['c54_groups']==1;assert c.c54[0]['rows']==2 and c.c54[0]['flags']['fd4_exactref_joint']=={'true':1,'false':1}; assert c.refs[0]['match_count']==1;assert c.nested[0]['status']=='READ';assert any(x['topic']=='E_TRAINING' for x in c.hits)
   over=list(csv.DictReader((d/'COORDINATE_OVERLAPS.csv').open()));assert any(x['exact_intersection']=='1' for x in over)
   if a.np is not None:assert c.npz_coords[0]['unique_coordinates']==2
  with zipfile.ZipFile(d/'evidence.zip') as z: assert z.testzip() is None
 print('SELFTEST_PASS: CSV, coordinate overlap, source locators, SHA references, C54 grouping, logs, nested archives, optional NPZ, ZIP')
if __name__=='__main__':run()
