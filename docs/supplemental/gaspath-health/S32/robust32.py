from fit32 import *
def arrays():
 d=data();p=d['p'];g=d['g'];y=d['y']
 x=np.load(A/'aligned.npz')['w'];u=x[:,56:64].mean(1)
 assert np.allclose(inputs(x)[0],d['x'],atol=1.e-5)
 temp=(u[:,6]-20)/10;pr=(u[:,7]-100)/5;P=(u[:,1]-4000)/1000
 N=u[:,4]/np.sqrt((u[:,6]+273.15)/288.15)
 c=np.column_stack([P,temp,pr]);z=np.column_stack([N,u[:,5]])
 t=np.load(R/'thermal0.npz');r=np.load(R/'thermal1.npz')
 f=t['origin'][:,2::2];a=t['delta'][:,::2];b=r['delta'][:,::2]
 e=np.c_[predictors(d)['power'],f]
 delta=d['x'][:,-16:,0].mean(1)
 m=np.c_[delta,f[:,1],f[:,3],abs(delta)]
 def blocks(a,b):return (a[:,:,None]*b[:,None,:]).reshape(len(g),-1)
 conditions=np.c_[e,blocks(m,c),abs(f),abs(delta)]
 aux=(x[:,64:,2:4]-u[:,None,2:4]).reshape(len(g),12,8,2).mean(2).reshape(len(g),24)
 sets={'point':conditions,'load':np.c_[e,blocks(m,c[:,:1]),abs(f),abs(delta)],'mechanical':np.c_[conditions,blocks(m,z)],'feedback':np.c_[conditions,aux]}
 return d,{'filter':e,'prior':np.c_[e,a],'random':np.c_[e,b],'point':conditions,'pointpre':np.c_[conditions,a],'pointrandom':np.c_[conditions,b],'shared':np.c_[e,np.load(R/'modes0.npz')['shared']]}
def solve(x,y,g,dp,idx,te,penalty,limit,power):
 a=x[idx].astype(float);b=x[te].astype(float);u=y[idx]
 _,i,n=np.unique(g[idx],return_inverse=True,return_counts=True)
 wt=1/n[i]/len(n);wt*=np.minimum(1,power/np.maximum(abs(dp[idx]),1))**2
 wt/=np.bincount(i,weights=wt)[i]*len(n)
 mu=wt@a;sd=np.sqrt(wt@((a-mu)**2)).clip(1e-6)
 a=np.column_stack([np.ones(len(a)),(a-mu)/sd]);b=np.column_stack([np.ones(len(b)),(b-mu)/sd])
 Z=np.eye(a.shape[1])*penalty*(a.shape[1]-1);Z[0,0]=0
 w=wt
 for k in range(10):
  H=a.T*w;r=np.linalg.solve(H@a+Z,H@u)
  if limit>=99:break
  w=wt*np.minimum(1,limit/np.maximum(abs(a@r-u),1.e-7))
 return b@r
def main():
 h=lock('robust');d,F=arrays();g=d['g'];p=d['p'];dp=d['dp'];y=d['y']
 pred=dict(np.load(R/'gain.npz'));ids=np.unique(g[p==0])
 rows=[];pairs=[]
 grid=[(pen,m,q) for pen in alphas for m,q in [(99,1e6),(.15,1e6),(.3,1e6),(.6,1e6),(1.2,1e6),(99,150),(99,300),(.3,150),(.3,300)]]
 for name,x in F.items():
  key='rob_'+name
  def model(tr,te,cfg):return solve(x,y,g,dp,tr,te,*cfg)
  losses=[]
  for k in [14,21]:
   tr=np.isin(g,ids[:k]);te=np.isin(g,ids[k:k+7])
   v=np.column_stack([model(tr,te,c) for c in grid]);losses.append(by(abs(v-y[te,None]),g[te]))
  loss=np.vstack(losses).mean(0);j=loss.argmin()
  rows.extend([[name,*c,loss[i],int(i==j)] for i,c in enumerate(grid)])
  v=np.zeros(len(y));v[p>0]=model(p==0,p>0,grid[j]);pred[key]=v
  pairs.extend([(key,c) for c in ['legacy','filters','enriched','rob_filter','rob_random','rob_prior'] if c!=key])
  print(name,grid[j],loss[j],flush=True)
 write('robust_grid',rows,'method penalty huber power validation chosen')
 save('reweight',**pred)
 evaluate(d,pred,pairs,'robust')
 print('complete')
if __name__=='__main__':main()
