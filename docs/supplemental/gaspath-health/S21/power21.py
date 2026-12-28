from matched21 import *
def main():
 lock=guard('direction')
 d=load();j=np.load(R/'simple.npz')['ix']
 prev,q=base(d,j);g=d['grp'][j];c=d['period'][j]==1
 valid=d['step'][j]>48;cal=valid&c;te=valid&~c
 w=dict(np.load(R/'Bweights.npz'))
 beta=w['bounded'].sum(1,keepdims=True)
 w.update(fixed=np.zeros_like(q),mean_signed=equalize(np.full_like(beta,beta[c].mean()),q))
 a=np.load(R/'trials.npz');tr=a['a'];pos=a['j'];p=a['p'];ix=np.searchsorted(j,pos)
 ii=np.stack([np.flatnonzero(a['k']==label) for label in np.flatnonzero(tr[:,2]==72)])
 assert np.array_equal(j[ix],pos)
 r=d['h'][j,-30:,0];change=r[:,-5:].mean(1)-r[:,:5].mean(1)
 move=d['move'][j]
 subsets=dict(up=change>=50,down=change<=-50,swing=move&(abs(change)<50),small=~move)
 assert np.all(sum(o.astype(int) for o in subsets.values())==1)
 raw=d['err'][j];hist=d['err'][prev];rows=[];data={};pairs=[]
 for name in ('bounded','strict','fixed','kernel20','zeroKernel','mean_signed','tiny','randB','frozen'):
  v=w[name];err=raw-(v*hist).sum(1);score=consecutive(err);score[~valid]=0.
  cut=np.quantile(abs(score[cal]),.99,method='higher')
  if name=='bounded':chosen=cut
  delta=p[:,-1]-(v[ix]*p[:,:48]).sum(1)
  loc=ix[ii];platform=loc[:,144:288]
  hits=[]
  for lim in [cut,chosen]:
   quiet=abs(score[loc])<=lim
   hits.append(np.mean([quiet&(sign*consecutive(err[loc]+sign*2*delta[ii])>lim) for sign in (-1,1)],0)[:,144:288])
  for sub,m in subsets.items():
   t=te&m
   a0=m[platform];ids=platform[a0]
   stats=[by(z[t],g[t]) for z in [abs(err),err,abs(score)>cut]]+[by(x[a0],g[ids]) for x in hits]
   for l,x in zip(['mae','residual','bg','plateau','common_plateau'],stats):
    data[name,sub,l]=x
   rows.append([name,sub,t.sum(),len(stats[0]),len(ids),len(stats[-1]),*[x.mean() for x in stats]])
 for (n,s,l),z in data.items():
  if n=='bounded':continue
  pairs.append([n,s,l,*confidence(data['bounded',s,l],z)])
 write('power',rows,'method direction endpoints segments plateau_points plateau_segments mae residual bg confirm common_confirm')
 write('power_pairs',pairs,'baseline direction metric segments higher predicted reference delta low high')
 print('COMPLETE',len(rows))
if __name__=='__main__':main()
