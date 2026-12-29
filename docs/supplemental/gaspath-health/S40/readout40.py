"""Check selected S38 readouts on frozen inputs by independent Cholesky solution."""
from base40 import *
import sys,fcntl,torch
torch.set_num_threads(1)
src=Path('runs/s38_codex');reports=Path('reports/s38_codex')
def main(card):
 lock=(R/f'audit{card}.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (D/f'readout{card}.csv').exists():return
 a=data();f=a['first'];n=f[28];g=a['rank'];z=a['Zc'];Y=a['Y']
 assert torch.cuda.device_count()==1
 print(card,torch.cuda.get_device_name(0),flush=True)
 h=a['h'];v=h-a['Z'][:,None]
 u=np.c_[v.reshape(len(v),4,16,3).mean(2).reshape(len(v),-1),v[:,-1],np.ptp(h,1),np.abs(np.diff(h,axis=1)).mean(1),v[:,-8:].mean(1),v[:,-30:].std(1)]
 dyn=np.column_stack([a['base'],u,(u[:,:,None]*z[:,None,:]).reshape(len(v),-1)])
 power=a['Z'][:,0]
 # Work in same physical output units; standardize feature blocks only.
 t=lambda u:torch.tensor(u,dtype=torch.float64,device='cuda')
 def solve(feat,y,penalties):
  X=[]
  for b in feat:
   b=b.astype(float);X.append((b-b[:n].mean(0))/b[:n].std(0).clip(1.e-8)/np.sqrt(b.shape[1]))
  H=np.column_stack(X);xy=np.column_stack([H[:n],y[:n]])
  for i,j in zip(f[:28],f[1:29]):
   xy[i:j]-=xy[i:j].mean(0)
   xy[i:j]/=np.sqrt((j-i)*28)
  x=t(xy[:,:-3]);out=y.copy();q=x.T@x;rhs=x.T@t(xy[:,-3:]);I=torch.eye(len(q),dtype=q.dtype,device=q.device)
  for l in set(penalties):
   if l==0:continue
   j=np.flatnonzero(penalties==l)
   beta=torch.cholesky_solve(rhs,torch.linalg.cholesky(q+I*l)).cpu().numpy()
   out[:,j]-=H@beta[:,j]
  return out
 def slope(c,p):
  s=np.zeros(2)
  for i,j in zip(f[:45],f[1:46]):
   if a['p'][i]!=p:continue
   x=power[i:j]-power[i:j].mean()
   s+=np.array([x@(c[i:j]-c[i:j].mean()),x@x])/(j-i)
  return s[0]/s[1]
 rows=[];ix=a['ix'];prev=f[g[ix],None]+np.arange(-48,0)
 for key in (['history'] if card==0 else [])+['native','middle']:
  tail=[] if key=='history' else [np.load(f'runs/s21_codex/enc{card}.npz')['b'] if key=='native' else np.load(src/f'enc{card}.npz')[key]]
  for family,report in [('pred','cv'),('extend','grid'),('add','addcv')]:
   df=pd.read_csv(reports/f'{report}{card}.csv')
   if family=='add':
    m=df[(df.base=='quadratic')&(df.branch==key)]
    pen=np.array([0,1e-4,1e-3,.01,.1,1.])[m[['T_index','N_index','P_index']].to_numpy().flatten().astype(int)]
    ft=tail if tail else [dyn[:,9:]];y=a['c'];name='quadratic_'+key
   else:
    m=df[df.method==key]
    pen=np.array([m.penalty.to_numpy()[np.argmin(m[k].to_numpy())] for k in ['T','N','P']])
    ft=[dyn,*tail];y=Y;name=key
   exact=np.load(src/f'{family}{card}.npz')[name]
   v=solve(ft,y,pen);diff=v-exact
   err=np.abs(diff[ix]-diff[prev].mean(1)).max(0)
   assert np.max(err)<1.e-5,(key,family,err)
   rows.append([key,family,*pen,*err,*[slope(exact[:,2],p) for p in (0,1)],slope(Y[:,2],1),slope(a['c'][:,2],1)])
 table(f'readout{card}',rows,'method family penalty_T penalty_N penalty_P err_T err_N err_P train_slope cal_slope raw_cal_slope plain_cal_slope')
 print('checked',len(rows),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
