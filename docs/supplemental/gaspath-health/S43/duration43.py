"""Independent reconstruction from minute channels, including intermediate half hours."""
from base43 import *
from matched37 import minute
from score42 import watch
def reconstruct(d):
 m,x=minute();t=m.index.values.astype('datetime64[s]').astype(int)
 orig=np.load('runs/s38_codex/sample.npz');ends=np.load('runs/s26_codex/aligned.npz')['end']
 ranks,starts=np.unique(orig['g'],return_index=True)
 groups=m[m.usable].groupby('segment');n=groups.size()
 extra=n.index[(~n.index.isin(ranks))&(n.index>ranks[44])&(n>=900)]
 inlet=(x(90)+x(94))*.5
 raw=np.c_[x(155),inlet,x(66),np.mean([x(k) for k in [220,221,222,223,224,227,228,229]],0),x(262)*np.sqrt(288.15/(273.15+inlet)),1e3*x(60)]
 past=[];obs=[];fx=[];fu=[];conditions=[];xx=[];yy=[];A=[];B=[];offsets=[]
 for j,k in enumerate([*ranks,*extra]):
  start=m.index.get_loc(groups.get_group(k).index[0]);z=np.searchsorted(t,ends[starts[j]]-1800) if j<75 else start+60
  steps=int((d['pos'][d['g']==j].max()+13)*3)
  z2=z+10*steps
  offsets.append(z-start)
  assert np.all(np.diff(t[z:z2])==60) and m.usable.values[z:z2].all() and np.all(m.segment.values[z:z2]==k)
  r=raw[z:z2].reshape(steps,10,6).mean(1);p,a,b=(r[:,:3]/[1000,10,1]-[5,2.5,100]).T
  X=np.c_[p,a,b,p*p,p*a,p*b,a*a,a*b,b*b];Y=r[:,3:]
  conditions.append(r[:,:3]);xx.append(X);yy.append(Y)
  if j<28:
   A.append((X-X.mean(0))/np.sqrt(steps));B.append((Y-Y.mean(0))/np.sqrt(steps))
 beta=np.linalg.lstsq(np.vstack(A),np.vstack(B),rcond=None)[0]
 checks=[]
 def check(name,z,q):
  diff=abs(z-q).max();assert diff<1.e-7,(name,diff);checks.append([name,int(np.size(q)),float(diff)])
 check('beta',beta,old()['coef']);u=[]
 for j,(X,Y,U) in enumerate(zip(xx,yy,conditions)):
  c=Y-X@beta;c-=c[:36].mean(0)
  for i in range(48,len(c)-35,3):
   fx.append(c[i:i+36]);fu.append(U[i:i+36]);past.append(c[i-48:i]);u.append(U[i-48:i]);obs.append(c[i:i+36].reshape(12,3,3).mean(1))
 obs=np.stack(obs)
 check('x',np.stack(past),d['x']);check('u',np.stack(u),d['u'])
 check('target',obs.reshape(-1,6,2,3).mean(2)[:,[0,2,5]],d['y'])
 table('rebuild',checks,'quantity count maximum')
 save('observed',future=obs,fx=np.stack(fx),fu=np.stack(fu))
 return obs
def main():
 d=data();obs=reconstruct(d);g=d['g'];p=d['p'];test=p==2
 x=d['x'][:,:,[0,2]];prev=x[:,-6:-3].mean(1);now=x[:,-3:].mean(1)
 L,f,h,c=watch(d);dir=np.where((prev>L)&(now>L),1,np.where((prev<-L)&(now<-L),-1,0))
 assert np.array_equal((dir!=0).any(1),f)
 v=obs[:,:,[0,2]]*dir[:,None,:]/L;z=v.reshape(-1,6,2,2).mean(2)
 end=(z[:,-1]>1).any(1);assert np.array_equal(end,h(d['y'])[:,-1])
 half=((v>1).all(1)).any(1);hour=((z>1).all(1)).any(1)
 first=f&np.r_[True,(np.diff(g)!=0)|~f[:-1]]
 pairs=(v[:,1:]<=1)&(v[:,:-1]<=1)
 # In a given channel the first ten half-hours include at least two consecutive sub-limit readings.
 back=(((pairs[:,:9]).any(1))&(z[:,-1]>1)).any(1)
 back1=(((v[:,:10]<=1).any(1))&(z[:,-1]>1)).any(1)
 assert (half<=hour).all() and (hour<=end).all()
 pred={}
 for key in ['dual','post','direct','response','boundary','role','uniform','native']:
  pred[key]=np.stack([h(np.load(R/f'{key}_{i}.npz')['y'])[:,-1] for i in range(420,425)])
 for key in ['orig','s42','lag_mlp','add_mlp','scale']:
  pred[key]=np.stack([h(z0)[:,-1] for z0 in np.load(R/'baselines.npz')[key]])
 misses=end&~pred['dual'].any(0)
 rows=[];model=[];span=[]
 for label,q in [('all',test&f),('other',test&f&~d['case']),('first',test&first),('first_other',test&first&~d['case']),('extra',(p==3)&f),('first_fit',(p==0)&first),('first_cal',(p==1)&first),('miss',test&first&misses),('detected',test&first&end&pred['dual'].all(0))]:
  rows.append([label,q.sum(),len(set(g[q])),end[q].sum(),hour[q].sum(),half[q].sum(),back1[q].sum(),back[q].sum(),sum(q&d['move']),sum(q&misses)])
  for i in range(6):
   t=(z[:,i]>1).any(1)
   span.append([label,i+1,q.sum(),sum(t&q),sum(t&q&end)])
  if label not in ['all','other','first','first_other']:continue
  for m,dec in pred.items():
   for l,y in [('sixth',end),('six_hourly',hour),('twelve_halves',half)]:
    bad=~dec&y;w=dec&~y
    model.append([label,m,l,q.sum(),sum(q&y),sum(q&~y),bad[:,q].sum(1).mean(),w[:,q].sum(1).mean(),sum(q&bad.all(0)),sum(q&bad.any(0))])
 table('duration',rows,'sample count groups endpoint hours halves recross1 recross2 moving missed_all')
 table('hourly',span,'sample hour points held held_and_final')
 table('distinguish',model,'sample method target points positives negatives missed false_hold missed_every missed_any')
if __name__=='__main__':main()
