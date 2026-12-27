from common5 import *
D=Path('reports/s8_codex'); R=Path('runs/s8_codex')
c=np.load(O/'selected.npz')['cuts']
cal=(first>=c[1])&(last<c[2]);te=first>=c[2]
seq=I[cal|te]
models=['ridge','raw']+[f'{k}_{t}' for k in ('pre','rand') for t in ('last','shared','branch','split')]
targets=['temperature','speed','pressure','local']
vec=y[q]-y[q-5]
def mean(v,g):
 return np.stack([v[g==a].mean(0) for a in np.unique(g)])
def audit():
 out=[];comp=[]
 for size in ['full','few']:
  errs={'persistence':np.column_stack([abs(vec[seq,:3]),abs(vec[seq,3:]).mean(1)])}
  for k in models:
   files=[]
   for seed in ([0] if k=='ridge' else [42,123,789]):
    p=R/f'{size}_{k}_{seed}.npz'
    assert p.exists(),p.name
    f=np.load(p)
    assert np.array_equal(f['idx'],seq) and f['kind'].item()==k and f['seed'].item()==seed
    z=f['pred']
    assert z.shape==(len(seq),11) and np.isfinite(z).all() and abs(z[:,3:].sum(1)).max()<1.e-4
    err=abs(vec[seq]-z)
    files.append(np.column_stack([err[:,:3],err[:,3:].mean(1)]))
   errs[k]=np.mean(files,0)
  for phase,m in [('cal',cal),('late',te)]:
   for label,sub in [('all',m),('stable',m&(tag==0)),('up',m&(tag==1)),('down',m&(tag==-1))]:
    g=s[sub];ix=sub[seq]
    scores={k:mean(err[ix],g) for k,err in errs.items()}
    for k,v in scores.items():
     out.append([size,phase,label,k,len(g),len(v),*v.mean(0)])
    for k in ['persistence','ridge','raw','pre_split','pre_shared','pre_last','rand_branch']:
     diff=scores['pre_branch']-scores[k]
     for u,name in enumerate(targets):
      a=diff[:,u]
      comp.append([size,phase,label,k,name,len(a),a.mean(),*ci(a),(a<0).sum()])
 pd.DataFrame(out,columns=['size','period','history','model','points','runs',*targets]).to_csv(D/'mae.csv',index=False,float_format='%.9f')
 pd.DataFrame(comp,columns='size period history other target runs diff lo hi wins'.split()).to_csv(D/'paired.csv',index=False,float_format='%.9f')
 print('verified',len(out),len(comp))
if __name__=='__main__':audit()
