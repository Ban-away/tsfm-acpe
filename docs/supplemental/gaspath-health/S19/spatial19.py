from common19 import *
def run():
 v,a,i,t,sc,y=data(96);g=a[:,1]
 h,peak,d=timing(v,96)
 raw=v[:,:,10:];base=raw[:,55:64].mean(1)
 names=np.load(R/'set96.npz')['cols'][10:]
 rows=[];test=[]
 for j,name in enumerate(names):
  others=np.arange(8)!=j
  gap=h[:,3+j]-np.nanmedian(h[:,3:][:,others],axis=1)
  gap[(np.isfinite(h[:,3:][:,others]).sum(1)<5)]=np.nan
  z0=base[:,j]-np.median(base[:,others],axis=1)
  td=raw[:,152:161].mean(1)-base
  local=td[:,j]-np.median(td[:,others],axis=1)
  amp=local*200/a[:,3]
  for k in range(3):
   for desc,m in [('all',a[:,2]==k),('up',(a[:,2]==k)&(a[:,3]>0)),('down',(a[:,2]==k)&(a[:,3]<0))]:
    for q,r in [('lag',gap),('delta200',amp),('level',z0),('abs_level',abs(z0)),('abs_change',abs(local))]:
     sel=m&np.isfinite(r)
     if sel.sum():rows.append([int(name),k,desc,q,*summary(r[sel],g[sel])])
  # Increment and leave-one-out level under hypothetical offsets on every sample.
  for path in ['single','common']:
   shifted=raw.copy()
   if path=='single':shifted[:,:,j]+=2
   else:shifted+=2
   delta=shifted[:,152:161].mean(1)-shifted[:,55:64].mean(1)
   level=shifted[:,55:64].mean(1)
   direct=level[:,j]-np.median(level[:,others],axis=1)-z0
   error=np.max(abs(delta-td))
   assert error<1e-8 and np.max(abs(direct-(2 if path=='single' else 0)))<1e-8
   test.append([int(name),path,2,np.median(direct),error])
 write('spatial',rows,'channel partition group metric events segments positive zero negative positive_segments q25 median q75 seg_median low high')
 write('blindspot',test,'channel path offset relative_level_change largest_delta_change')
 print('COMPLETE')
if __name__=='__main__':run()
