"""Refresh just the affected folds when upgrading the early all-fit normalization.
Not needed for a fresh run. Preserve original private caches outside final products.
"""
from separate38 import *
import estimate38 as e
def main(card):
 lock=(R/f'recheck{card}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 backup=R/f'initial{card}'
 backup.mkdir(exist_ok=True)
 for name in ('pred','extend','add','cv','grid','addcv'):
  src=(R if name in ('pred','extend','add') else D)/(name+str(card)+('.npz' if name in ('pred','extend','add') else '.csv'))
  if not (backup/src.name).exists():
   (backup/src.name).write_bytes(src.read_bytes())
 def read(k):return dict(np.load(backup/f'{k}{card}.npz'))
 def scores(k):return pd.read_csv(backup/f'{k}{card}.csv')
 data,begin,g=arrays();y=data['Y'];s=data['i']
 xs=read('pred');ext=read('extend');more=read('add')
 cv=scores('cv');grid=scores('grid');ac=scores('addcv');counts=[]
 e.alphas=[1.e-8,1.e-7,1.e-6,1.e-5,.0001,.001,.01,.1,1.]
 def evaluate(feat,k,resp):
  out=[]
  for n in (13,18,23):
   f=prefix(feat,k,n,card)
   c=fit(f,resp[n],begin,g,n,n+5)
   ix=np.flatnonzero((g>=n)&(g<n+5)&(s>=48))
   out.append(means(abs(errors(c,begin,g,ix,'previous')),g[ix]))
  return np.concatenate(out).mean(0)
 for k,f in models(card,data):
  if k not in ('middle','half','twice','direct','swap','last','outside'):continue
  loss=evaluate(f,k,{n:y for n in (13,18,23)})
  for tag,df,off,target in [('main',cv,4,xs),('full',grid,0,ext)]:
   match=df.method==k
   q=df.loc[match];assert np.allclose(q.penalty,e.alphas[off:])
   old=q[['select_T','select_N','select_P']].values.argmax(0)
   best=loss[off:].argmin(0);changed=old!=best
   if changed.any():
    new=fit(f,y,begin,g,28,75)
    target[k][:,changed]=new[:,best[changed]+off,np.flatnonzero(changed)]
   counts.append([tag,k,int(changed.sum()),float(np.max(abs(loss[off:]-q[['T','N','P']].values)))])
   df.loc[match,['T','N','P']]=loss[off:]
   df.loc[match,['select_T','select_N','select_P']]=(np.arange(len(q))[:,None]==best).astype(int)
  print(card,k,counts[-2:],flush=True)
 e.alphas=e.alphas[4:]
 yy={n:init(data,begin,g,n)[0] for n in (13,18,23,28)}
 pre=np.load(f'runs/s21_codex/enc{card}.npz')['b'];cache=np.load(R/f'enc{card}.npz')
 for key in ['middle','isolated','outside','swap']:
  f=[cache['middle']-pre] if key=='isolated' else [cache[key]]
  loss=evaluate(f,key,yy)
  loss=np.vstack([np.array([ac.loc[(ac.branch==key)&(ac.base==base),['T_plain','N_plain','P_plain']].values[0] for base in labels]).ravel(),loss])
  sel=loss.argmin(0)
  on=loss[1:].argmin(0)+1
  full=fit(f,yy[28],begin,g,28,75)
  v=np.concatenate([yy[28][:,None,:],full],axis=1)
  for j,base in enumerate(labels):
   cols=np.arange(j*3,j*3+3);match=(ac.base==base)&(ac.branch==key)
   old=ac.loc[match,['T_index','N_index','P_index']].values[0]
   counts.append(['split',key+'_'+base,int((old!=sel[cols]).sum()),float(np.max(abs(loss[sel[cols],cols]-ac.loc[match,['T','N','P']].values[0])))])
   ac.loc[match,['T_index','N_index','P_index']]=sel[cols]
   ac.loc[match,['T','N','P']]=loss[sel[cols],cols]
   more[base+'_'+key]=v[:,sel[cols],cols]
   more[base+'_'+key+'_on']=v[:,on[cols],cols]
 for k,v in [('pred',xs),('extend',ext),('add',more)]:
  np.savez(R/f'{k}{card}.npz',**v)
 for k,v in [('cv',cv),('grid',grid),('addcv',ac)]:
  v.to_csv(D/f'{k}{card}.csv',index=False,float_format='%.10g')
 table(f'foldcheck{card}',counts,'grid method changed max_difference')
 print('complete',card,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
