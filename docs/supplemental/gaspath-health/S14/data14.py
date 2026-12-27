from joint13 import union
from phase13 import inputs,Path,atomic,np,pd,hashlib,sys,fcntl
from fit13 import by,avg,split,weights
R=Path('runs/s14_codex');D=Path('reports/s14_codex')
def lock(k):
 fd=(R/(k+'.lock')).open('a');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);return fd
def load():
 w,y,c,l,f,s,g=union()
 assert not set(g[f==0])&set(g[f!=0]) and not set(g[f==1])&set(g[f!=1])
 return w,y,c,l,f,s,g
def prepare(w):
 v=w.copy();v[:,128:,10:]=0
 x=inputs(v);x[:,128:,3:]=np.nan
 return x-x[:,120:128].mean(1,keepdims=True)
