"""Independent chronological half-hour windows, two devices on disjoint calendar months."""
from pathlib import Path
import torch,numpy as np,pandas as pd,sys,fcntl,json
torch.set_num_threads(1)
R=Path('runs/s39_codex');D=Path('reports/s39_codex')
def save(k,rows,header):
 f=pd.DataFrame(rows,columns=header.split());assert np.isfinite(f.select_dtypes('number')).all().all()
 f.to_csv(D/(k+'.csv'),index=False,float_format='%.11g')
def base():
 a=dict(np.load('runs/s38_codex/sample.npz'));end=np.load('runs/s26_codex/aligned.npz')['end']
 assert len(end)==35917 and np.all(np.diff(end)>=1800)
 assert json.load(open('runs/sec_v4/earlier.json'))['cols'][3:8]==['P487','P262','P60','P90','P94']
 return a,end
lags=np.arange(-12,13)
def calc(x,lib):
 # x: time, power, vane, shaft, Tin1, Tin2, power turbine RPM.
 v=x[:,:,2];n=x[:,:,3];z=n/(((x[:,:,4]+x[:,:,5])*.5+273.15)/288.15)**.5
 out=[]
 for h in [1,8]:
  dv=v[:,h:]-v[:,:-h]
  for u in [z,n]:
   du=(u[:,h:]-u[:,:-h])[:,12:-12]
   du=du-du.mean(1,keepdims=True)
   each=[]
   for j in lags+12:
    y=dv[:,j:j+du.shape[1]];y=y-y.mean(1,keepdims=True)
    each.append(lib.stack([(du*du).sum(1),(y*y).sum(1),(du*y).sum(1)],1))
   out.append(lib.stack(each,1))
 return lib.stack(out,1)
def run(card):
 lock=(R/f'lag{card}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 dest=R/f'lag{card}.npz'
 if dest.exists():return
 a,end=base();seen=np.zeros(len(end),int);ok=np.zeros(len(end),bool)
 stat=np.zeros((len(end),4,25,3));paths=sorted(Path('runs/s23_codex/monthly').glob('??????.npy'))
 err=0.;cols=[0,2,4,5,7,8,10]
 for j,path in enumerate(paths):
  if j%2!=card:continue
  x=np.load(path,mmap_mode='r')
  sel=np.flatnonzero((end-1>=x[0,0])&(end-1<=x[-1,0]))
  if not len(sel):continue
  m=x[:,cols].copy();del x
  assert m.shape[1]==7
  if j:
   prev=np.load(paths[j-1],mmap_mode='r')[-1800:][:,cols]
   m=np.concatenate([prev,m])
  t=m[:,0];assert np.all(np.diff(t)>=0)
  for b in range(0,len(sel),256):
   idx=sel[b:b+256];tt=end[idx,None]+np.arange(-1800,0)
   block=m[(np.searchsorted(t,tt[:,0])[:,None]+np.arange(1800)).clip(0,len(t)-1)]
   good=((block[:,:,0]==tt)&np.isfinite(block).all(-1)&(block[:,:,1]>=1200)&(block[:,:,3]>=10000)&(block[:,:,6]>=7000)).all(1)
   seen[idx]+=1;ok[idx]=good;use=idx[good]
   if not len(use):continue
   y=block[good]
   pred=calc(torch.as_tensor(y,device='cuda',dtype=torch.float64),torch).cpu().numpy()
   ref=calc(y[:1],np)
   err=max(err,float((abs(pred[:1]-ref)/(1+abs(ref))).max()))
   stat[use]=pred
  if j%10==card:print('month',j,'usable',sum(ok),flush=True)
 assert err<1e-8 and seen.max()==1
 tmp=R/f'ltemp{card}.npz';np.savez(tmp,stat=stat,ok=ok,seen=seen,err=err);tmp.replace(dest)
 print('done',card,sum(ok),err)
def combine():
 a,end=base();parts=[dict(np.load(R/f'lag{k}.npz')) for k in range(2)]
 assert (sum(b['seen'] for b in parts)==1).all()
 ok=sum(b['ok'].astype(int) for b in parts)==1
 val=sum(b['stat'] for b in parts);g=a['g'];p=a['p']
 rows=[];coverage=[];picks=[];best={}
 for phase in range(3):
  for name,mask in [('moving',a['move']),('quiet',~a['move']),('all',p>=0)]:
   src=(p==phase)&mask;use=src&ok
   coverage.append([phase,name,sum(src),sum(use),len(np.unique(g[use])),max(float(b['err']) for b in parts)])
   group=np.stack([val[use&(g==k)].sum(0) for k in np.unique(g[use])])
   for j,(h,col) in enumerate([(1,'corrected'),(1,'raw'),(8,'corrected'),(8,'raw')]):
    z=group[:,j];den=(z[:,:,0]*z[:,:,1])**.5;valid=(den>1.e-10).all(1)
    cor=z[valid,:,2]/den[valid];assert np.max(abs(cor))<=1+1.e-10
    avg=cor.mean(0)
    if phase==0 and name=='moving':best[j]=int(avg.argmin())
    sel=best[j]
    for i,lag in enumerate(lags):rows.append([phase,name,h,col,len(cor),lag,avg[i],np.median(cor[:,i])])
    local=cor.argmin(1)
    picks.append([phase,name,h,col,len(cor),lags[sel],avg[sel],avg[12],lags[avg.argmin()],avg.min(),sum(local<12),sum(local==12),sum(local>12),sum(cor[:,sel]<0)])
 save('timing',rows,'phase subset difference speed groups lag mean median')
 save('peak',picks,'phase subset difference speed groups fit_lag fit_value zero best_lag best_value earlier simultaneous later negative')
 save('scope',coverage,'phase subset original valid groups cpu_error')
if __name__=='__main__':
 if sys.argv[1]=='combine':combine()
 else:run(int(sys.argv[1]))
