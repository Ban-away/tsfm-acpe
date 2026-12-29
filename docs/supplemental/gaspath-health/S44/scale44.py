from common44 import *
from scipy.signal import lfilter
def smooth(x,tau):
 if tau==0:return x
 r=np.exp(-1./tau)
 return lfilter([1-r],[1.,-r],x,axis=1,zi=x[:,:1]*r)[0]
def profile(P,Y,length):
 y=Y[:,:length];yy=(y*y).sum(1).clip(1e-14)
 curves=[]
 for tau in range(61):
  s=smooth(P,tau)
  x=s[:,320:320+length]-s[:,312:320].mean(1,keepdims=True)
  xy=np.einsum('nt,ntc->nc',x,y)
  loss=1-xy.clip(0)**2/((x*x).sum(1)[:,None].clip(1e-14)*yy)
  curves.append(loss)
 return np.stack(curves,axis=2)
def boot(q):
 n=len(q)
 w=np.random.default_rng(2044).multinomial(n,np.ones(n)/n,4000)/n
 r=(w@q.reshape(n,-1)).reshape(-1,*q.shape[1:])
 return q.mean(0).argmin(-1),r.argmin(-1)
def ci(x):return np.quantile(x,[.025,.975],method='nearest')
def main():
 h=lock('scale')
 d=data();y=np.load(R/'bench.npz')['truth']
 rows=[];out=[];choice=[];raw=[]
 for phase in range(5):
  sel=(d['p']==phase)&(abs(d['dp'])>=60)
  if phase==4:sel &= ~d['overlap']
  g=d['g'][sel];dp=d['dp'][sel];P=d['x'][sel,:,0].astype(float)
  z=profile(P,y[sel],96)
  opts={'full':(z,abs(dp)>=60)}
  if phase==0:
   opts.update(short=(profile(P,y[sel],80),abs(dp)>=60),large=(z,abs(dp)>=120),
               steady=(z,((P[:,320:].reshape(-1,6,16).mean(2)*np.sign(dp[:,None]))>=-10).all(1)))
  for subset,(loss,mask) in opts.items():
   L=[];index=[]
   for direction,k in [('rise',dp>0),('fall',dp<0),('both',abs(dp)>0)]:
    m=mask&k
    if not m.any():continue
    q=by(loss[m],g[m]);opt,rep=boot(q);L.append(q);index.append(np.unique(g[m]))
    for j,name in enumerate(['speed','pressure','temperature']):
     r=q[:,j].mean(0)
     rows.append([phase,subset,direction,name,m.sum(),len(q),opt[j],*ci(rep[:,j]),r[0],r[opt[j]],(loss[m,j].argmin(-1)==0).sum(),(loss[m,j].argmin(-1)==60).sum()])
     if phase==0 and subset=='full':
      raw.extend([[direction,name,tau,v] for tau,v in enumerate(r)])
    for j in [0,1]:
     out.append([phase,subset,direction,'T-N' if j==0 else 'T-P',len(q),opt[2]-opt[j],*ci(rep[:,2]-rep[:,j])])
   if len(L)<3:continue
   gl,a,b=np.intersect1d(index[0],index[1],return_indices=True)
   if not len(gl):continue
   opt2,rep2=boot(np.stack([L[0][a],L[1][b]],axis=1))
   for j,name in enumerate(['speed','pressure','temperature']):
    delta=opt2[0,j]-opt2[1,j];lo,hi=ci(rep2[:,0,j]-rep2[:,1,j])
    out.append([phase,subset,'rise-fall',name,len(gl),delta,lo,hi])
    if phase==0 and subset=='full':
     split=abs(delta)>=2 and lo*hi>0
     choice.append([name,opt[j],L[0][:,j].mean(0).argmin() if split else opt[j],L[1][:,j].mean(0).argmin() if split else opt[j],int(split),L[-1].mean((0,1)).argmin()])
 write('times',rows,'phase subset direction channel n groups tau low high direct residual zero cap')
 write('time_pairs',out,'phase subset contrast channel groups delta low high')
 write('choice',choice,'channel pooled rise fall separate shared')
 write('profile',raw,'direction channel tau loss')
 print(choice)
if __name__=='__main__':main()
