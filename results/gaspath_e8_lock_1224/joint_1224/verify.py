from pathlib import Path
import hashlib,os,tarfile,numpy as np,pandas as pd,sys,runpy,torch
os.chdir(Path(__file__).resolve().parent)
for k in ['DS02','DS04','HPC','HPTLPT','results']:
 p=Path(k+'.tgz')
 assert hashlib.sha256(p.read_bytes()).hexdigest()==Path(k+'.tgz.sha256').read_text().strip()
 with tarfile.open(p) as a:
  for t in a:
   assert t.isfile() and Path(t.name).name==t.name
   data=a.extractfile(t).read()
   if not Path(t.name).exists():Path(t.name).write_bytes(data)
   else:assert Path(t.name).read_bytes()==data
print('SHA OK')
files=list(Path('.').glob('*.pt'));assert len(files)==48
for file in files:
 state=torch.load(file,map_location='cpu',weights_only=True)
 assert all(torch.isfinite(v).all() for v in state['weights'].values()) and np.isfinite(np.load(file.with_suffix('.npy'))).all()
print('48 weights and residuals OK')
def check(self,path,*args,**kw):
 a=self.reset_index() if kw.get('index',True) else self.reset_index(drop=True)
 b=pd.read_csv(path)
 pd.testing.assert_frame_equal(a,b,rtol=1e-6,atol=1e-8,check_dtype=False)
 print(path,len(a),'ok')
pd.DataFrame.to_csv=check
for cmd in ['evaljoint.py final DS02 DS04 HPC HPTLPT','combine.py']:
 sys.argv=cmd.split()
 runpy.run_path(sys.argv[0],run_name='__main__')
print('OK')