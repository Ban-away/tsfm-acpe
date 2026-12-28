from fit23 import *
O=R
D=Path('reports/s24_codex'); R=Path('runs/s24_codex')
def lock(k):
 fd=(R/(k+'.lock')).open('a');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);return fd
def write(name,rows,cols):
 df=pd.DataFrame(rows,columns=cols.split())
 assert df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all(),name
 df.to_csv(D/(name+'.csv'),index=False,float_format='%.8f')
def source():
 a=arrays();small=select(a,32);large=select(a,96)
 z=np.union1d(small,large)
 return a,z,np.where(np.isin(z,large),6,2)
