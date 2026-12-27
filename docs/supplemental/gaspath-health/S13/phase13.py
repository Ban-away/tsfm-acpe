from samples13 import *
def inputs(w):
 temp=w[:,:,10:];mean=temp.mean(2)
 speed=w[:,:,4]/np.sqrt(((w[:,:,6]+w[:,:,7])/2+273.15)/288.15)
 c=np.stack([w[:,:,1],speed,w[:,:,5]*1000,mean],2)
 return np.concatenate([c,temp-mean[:,:,None]],2)
def phase(x,factor=1):
 # 0 low activity, 1 recent excursion, 2 current motion
 m=x[:,:,:2].reshape(len(x),-1,8,2).mean(2)
 out=[]
 for j in range(1,len(m[0]),2):
  d=m[:,j]-m[:,max(j-4,0)]
  active=(abs(d[:,0])>=30*factor)&(d[:,0]*d[:,1]>0)
  recent=np.ptp(m[:,max(j-15,0):j+1,0],1)>=60*factor
  out.append(np.where(active,2,np.where(recent,1,0)))
 return np.stack(out,1)
if __name__=='__main__':
 a=np.load(R/'panel.npz');x=inputs(a['w'][:,:128]);g=a['g'];rows=[]
 q=phase(x)[:,-1]
 for i in range(3):
  for j in range(3):
   u=(a['fold']==i)&(q==j)
   d=x[u,-8:].mean(1)-x[u,-40:-32].mean(1)
   rows.append([i,j,u.sum(),len(set(g[u])),*np.median(abs(d[:,:4]),0),sum(d[:,0]*d[:,1]>0)])
 p=pd.DataFrame(rows,columns='fold phase windows runs power speed pressure mean_T concordant'.split())
 p.to_csv(D/'phases.csv',index=False,float_format='%.7f');print(p.round(3).to_string(index=False))
