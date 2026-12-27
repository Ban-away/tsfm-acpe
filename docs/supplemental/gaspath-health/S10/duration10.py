from data10 import *
ids,X,Y,g,sets=view(96)
step=tb.step.values[ids]
rows=[]
for period,m in zip(['fit','cal','late'],sets):
 for h in [32,96]:
  v=Y[m,:h+1]*200/step[m,None,None]
  z=np.stack([np.median(v[g[m]==i],0) for i in np.unique(g[m])])
  end=np.median(z[:,-5:],1)
  t=np.argmax(z>=end[:,None]*.5,axis=1)
  valid=(end[:,:3]>0).all(1)
  dt=t[valid,2]-t[valid,0]
  rows.append([period,h,m.sum(),len(end),valid.sum(),*np.median(t[valid,:3],0),np.median(dt),sum(dt>0)])
p=pd.DataFrame(rows,columns='period seconds events runs valid speed pressure temp delay later'.split())
p.to_csv(D/'same_events.csv',index=False)
print(p.to_string(index=False))
