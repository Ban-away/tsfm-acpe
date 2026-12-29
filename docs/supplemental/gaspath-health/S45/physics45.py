from common45 import *
def main():
 guard=lock('physics')
 d=data();g=d['g'];p=d['p'];h=d['hi'];dp=d['dp'];m=masks(d);u=np.load(R/'aux.npz')
 w=u['aux'];y=u['ini'];c=d['c'];x=d['x'][:,:,0].astype(float)
 rel=x[:,320:].reshape(-1,6,16).mean(-1)
 rx=residual().mean(0)[:,-1];q=np.load(R/'reference.npz')['internal']
 progress=np.ptp(np.column_stack([rel,np.zeros(len(p))]),axis=1)/d['span']
 step=w[:,-16:].mean(1)
 a=np.column_stack([c,y[:,1:4],y[:,6:9],step,dp,d['span'],rel[:,-1]-rel[:,-2],progress])
 labs='power0 IAT filter fuel0 vane0 PT0 N0 P0 T0 setting fuel vane PT IATchange filterchange N P T net span lastDelta blockRatio'.split()
 assert len(labs)==a.shape[1]
 rows=[];modes=[];
 for key,z in m.items():
  for label,b in [('small',abs(dp)<60),('net',abs(dp)>=60),('rise',dp>=60),('fall',dp<=-60),('all',p>=0)]:
   j=z&h&b
   if sum(j)<3:continue
   v=a[j];e=rx[j];gg=g[j];R0=weights(gg)
   def cor(X,Y,W):
    def nrm(x):
     t=x-W@x
     return t/np.sqrt(W@(t*t)).clip(1.e-8)
    return (nrm(X).T*W)@nrm(Y)
   both=np.c_[e,q[j,0]]
   R1=cor(v,both,R0)
   R2=cor(abs(v),abs(both),R0)
   for t,name in enumerate(labs):
    rows.append([key,label,name,len(gg),*np.quantile(v[:,t],[.1,.5,.9]),*R1[t],*R2[t]])
   rel0=np.column_stack([d['span'][j],abs(dp[j]),abs(step[j])[:,[0,1,2,3,6,7,8]],progress[j]])
   modes.append([key,label,len(gg),len(set(gg)),*np.median(rel0,axis=0),R0@q[j,0]])
 write('relations',rows,'phase subset feature windows q10 q50 q90 speed pressure temperature bg absN absP absT absBG')
 write('trajectory',modes,'phase subset windows segments span net setting fuel vane PT speed pressure temperature blockRatio bg')
if __name__=='__main__':main()
