from samples12 import *
a=np.load(R/'panel.npz');g=a['g'];te=a['fold']==2;w=a['w'];x=w[:,:,10:]
y=(x[:,128:]-x[:,120:128].mean(1,keepdims=True)).reshape(len(w),8,16,8).mean(2)
rows=[]
for hist,h in [(64,96),(128,96),(128,128)]:
 pred={'hold':np.zeros_like(y)}
 for name in ['isolated','full','uni','raw']+(['selflocal','no_mech'] if hist==128 else []):
  src=('length0' if hist==64 else ('length1' if name in ['selflocal','no_mech'] else 'native0'))
  out=np.load(R/f'{src}_{name}.npz')['out']
  pred[name]=out.astype(float).reshape(len(x),-1,16,8).mean(2)
 for tag,m in [('all',te),('no_command_step',te&(np.ptp(w[:,128-hist:128+h,0],1)<=1)),('low_motion',te&(np.ptp(w[:,128-hist:128+h,1],1)<100))]:
  def score(k):
   e=y[m,:h//16]-pred[k][m,:h//16]
   c=e.mean(2,keepdims=True)
   return np.stack([pd.Series(abs(v).mean((1,2))).groupby(g[m]).mean().values for v in [e,c,e-c]],1)
  ref=score('isolated')
  for key in pred:
   b=score(key);e=b-ref
   ci=np.quantile(e[np.random.default_rng(42).integers(0,len(e),(5000,len(e)))].mean(1),[.025,.975],axis=0)
   rows.append([hist,h,tag,key,m.sum(),len(e),*b.mean(0),sum(e[:,0]>0),*ci[:,0],*ci[:,2]])
z=pd.DataFrame(rows,columns='history forecast subset model windows runs probe common local isolated_wins low high local_low local_high'.split())
z.to_csv(D/'length.csv',index=False,float_format='%.8f')
print(z.query("subset=='all'").round(4).to_string(index=False))
