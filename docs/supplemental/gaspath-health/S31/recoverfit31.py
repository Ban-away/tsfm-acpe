from common31 import *
from shortfit31 import train,ci
def layout(d):
 s=d['start'];e=d['end'];p=d['period']
 k=np.flatnonzero(d['stop'])+1;ok=np.isin(s[k],d['a'])
 w=k[ok];a=s[w];b=d['b'][np.searchsorted(d['a'],a)]
 assert np.array_equal(np.bincount(p[a]),[24,19,34])
 assert np.all(d['group'][a]==d['group'][b])
 return {'boundary':(e[:-1],s[1:]),'stop':(e[k-1],s[k]),'prior':(e[w-1],a),'next':(a,b),'late':(e[w-1],b),'inside':(d['a'],d['b']),'later_inside':(d['a'][~np.isin(d['a'],s)],d['b'][~np.isin(d['a'],s)])}
def main():
 h=lock('recoverfit')
 d=dict(np.load(R/'short.npz'));p=d['period'];g=d['group']
 values=dict(np.load(R/'shortr_within.npz'));raw=d['X']*d['sd']+d['mu']
 r=d['y'];z=np.load(S/'base.npz')
 origin=z['Z'][z['period']==0]
 power=raw[:,:,0].mean(1)
 y=r+((raw[:,:,:3].mean(1)-origin.mean(0))/origin.std(0))@z['B']
 lay=layout(d);summary=[];rows=[];comp=[];checks=[]
 x=d['X'][:,:,:3];blocks=x.reshape(len(x),8,8,3).mean(2);u=blocks-blocks.mean(1,keepdims=True)
 features=[]
 for tau in [2,8,24]:
  v=x.copy()
  for k in range(1,64):v[:,k]=v[:,k-1]+(1-np.exp(-1/tau))*(x[:,k]-v[:,k-1])
  features.extend([(x-v).mean(1),abs(x-v).mean(1),(x-v)[:,-1]])
 values['lags']=train(d,[u.reshape(len(x),-1),np.column_stack(features)],'within')
 values['block']=train(d,[u.reshape(len(x),-1)],'within')
 for name in ['plain','tangent','value','every','reverse','random1','random2','random3']:
  a=np.load(R/('rec_'+name+'.npz'))['features']
  values['paired_'+name]=train(d,np.split(a,2,axis=1),'within')
 values['paired_random']=np.mean([values['paired_random'+str(i)] for i in range(1,4)],0)
 # Fixed fitted correction for the earliest observed window after a stop candidate.
 c=np.zeros(len(r));i,j=lay['next'];cal=p[i]==0
 c[i]=np.median(r[i[cal]]-r[j[cal]])
 # Include the one post-stop head with no complete second window in the boundary comparison.
 c[lay['stop'][1]]=c[i[0]]
 values['stop_constant']=c
 save('recfit',**values)
 for case,(i,j) in lay.items():
  for phase,k in [('fit',0),('cal',1),('post',2)]:
   ok=p[j]==k;I=i[ok];J=j[ok];gg=g[J];m=len(I)
   if m==0:continue
   dp=power[J]-power[I];dr=r[J]-r[I];dy=y[J]-y[I]
   summary.append([case,phase,m,len(set(gg)),dp.mean(),sum(dp>0),dy.mean(),sum(dy<0),dr.mean(),sum(dr<0),abs(dr).mean()])
   vals={}
   for name,f in values.items():
    err=r-f;v=err[J]-err[I];e=abs(v);out=by(e,gg);vals[name]=out
    cut=abs(err[j[p[j]==1]]-err[i[p[j]==1]]).max()
    # Only for a newly imposed offset at the later window, not a simultaneous shift.
    both=lambda A:by(((e<=cut)&(e+cut<A)).astype(float),gg).mean()
    rows.append([case,phase,name,m,len(out),out.mean(),np.median(e),np.mean(v),sum(e>2),sum(e>4),cut,np.mean(e>cut),both(2),both(4)])
   if k==2:
    for key in ['paired_tangent','paired_every','load','split','all']:
     for ctrl in ['previous','load','all','random','stop_constant','stats3','stats13','block','lags','paired_plain','paired_random','paired_reverse','paired_value']:
      if key==ctrl:continue
      dif=vals[key]-vals[ctrl]
      comp.append([case,key,ctrl,len(dif),sum(dif<0),dif.mean(),*ci(dif)])
 write('restart',summary,'subset phase pairs runs power_delta rising_power raw_temp_delta raw_declines corrected_delta corrected_declines pooled_mae')
 write('recovery',rows,'subset phase method pairs runs mae median_abs bias above2 above4 cut background both2 both4')
 write('recovery_effect',comp,'subset method control runs better delta low high')
 print('COMPLETE',c.max())
if __name__=='__main__':main()
