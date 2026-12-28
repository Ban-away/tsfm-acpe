from common26 import Path,np,pd,os,sys,hashlib,fcntl,sig,save,data,by,interval
from common26 import R as O,S
from alarm26 import percentile
D=Path('reports/s27_codex'); R=Path('runs/s27_codex')
seeds=(42,123,789)
def lock(key):
 fd=(R/(key+'.lock')).open('a');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);return fd
def write(name,rows,keys):
 df=pd.DataFrame(rows,columns=keys.split())
 assert len(df)>0 and df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all(),name
 tmp=D/(name+'.tmp');df.to_csv(tmp,index=False,float_format='%.9f');tmp.replace(D/(name+'.csv'))
def source():
 a=np.load(O/'aligned.npz')
 s=np.load(O/'short.npz')
 assert np.array_equal(a['i'],s['i'])
 return {k:a[k] for k in ['i','f','g','t','power']},s['power'][:,:,3:]
