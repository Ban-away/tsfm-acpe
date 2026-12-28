from summary21 import *
from audit21 import confidence
def equalize(s,q):
 # Preserve the learned row sum exactly and meet its suffix budget.
 direction=transform(q)
 a=direction[:,::-1].cumsum(1)[:,::-1]
 b=s*np.arange(48,0,-1)/48.
 margin=np.maximum(.2000001-np.sign(a)*b,0)
 scale=np.minimum(1,(margin/np.maximum(abs(a),1e-10)).min(1))
 return s/48+direction*scale[:,None]
def main():
 lock=guard('match')
 d=load();j=np.load(R/'simple.npz')['ix']
 prev,q=base(d,j);g=d['grp'][j];c=d['period'][j]==1;t=~c
 valid=d['step'][j]>48;cal=valid&c;te=valid&t
 weights=dict(np.load(R/'Bweights.npz'));beta=weights['bounded'].sum(1,keepdims=True)
 assert beta.min()>-1.e-6 and beta.max()<.200001
 avg=beta[c].mean()
 W={k:weights[k] for k in ('bounded','strict','kernel20','zeroKernel','signedKernel','tiny','randB','frozen','uniform20')}
 W.update(same_uniform=np.broadcast_to(beta/48,q.shape),same_kernel=q*beta,same_signed=equalize(beta,q),mean_kernel=avg*q,mean_signed=equalize(np.full_like(beta,avg),q))
 a=np.load(R/'trials.npz');tr=a['a'];pos=a['j'];p=a['p'];ix=np.searchsorted(j,pos)
 bg=[];resp=[];res={};compare=[];anchor=[];raw=d['err'][j];hist=d['err'][prev]
 for name,w in W.items():
  gain=w.sum(1)
  if name.startswith('same_'):assert np.max(abs(gain-beta[:,0]))<1e-7
  assert abs(w[:,::-1].cumsum(1)).max()<.200002
  err=raw-(w*hist).sum(1);score=consecutive(err);score[~valid]=0.
  cut=np.quantile(abs(score[cal]),[.99,.95],method='higher')
  if name=='bounded':chosen=cut[0]
  anchor.append([name,gain[c].mean(),gain[t].mean(),np.max(abs(gain-beta[:,0])),np.max(abs(w[:,::-1].cumsum(1)))])
  for kind,lim in [('own',cut[0]),('matched',chosen),('five',cut[1])]:
   m=abs(score)>lim
   for sub,v in [('all',te),('moving',te&d['move'][j]),('without_case',te&~d['case'][j])]:
    maes=by(abs(err[v]),g[v]);rates=by(m[v],g[v])
    bg.append([name,kind,sub,lim,m[cal].mean(),len(maes),maes.mean(),rates.mean()])
    res[name,kind,sub,'mae']=maes;res[name,kind,sub,'bg']=rates
   delta=p[:,-1]-(w[ix]*p[:,:48]).sum(1)
   for hr in [0,24,72,168]:
    trials=np.where(tr[:,2]==hr)[0]
    ii=np.stack([np.flatnonzero(a['k']==label) for label in trials]);group=tr[trials,3]
    b=err[ix[ii]];quiet=abs(score[ix[ii]])<=lim
    for amp in [2,4]:
     o=hr*2;v=[]
     for sign in (-1,1):
      a1=consecutive(b+sign*amp*delta[ii])*sign
      hits=quiet&(a1>lim);rev=quiet&(a1< -lim)
      v.append(np.stack([hits[:,o:o+144].mean(1),hits[:,o+143],rev[:,o+144:].any(1)],axis=1))
     values=by(np.mean(v,0),group)
     resp.append([name,kind,hr,amp,len(ii),len(values),*values.mean(0)])
     for k,l in enumerate(['plateau','end','reverse']):res[name,kind,str(hr)+'h_'+str(amp),l]=values[:,k]
 for (name,kind,sub,l),r in res.items():
  if name!='bounded':
   compare.append([name,kind,sub,l,*confidence(res['bounded',kind,sub,l],r)])
 write('matched_mass',anchor,'method calibration_mean later_mean peak_diff maximum_suffix')
 write('matched_bg',bg,'method threshold subset limit calibration segments mae bg')
 write('matched_response',resp,'method threshold hours amp trials segments plateau end reverse')
 write('matched_pairs',compare,'baseline threshold cohort metric segments higher predicted reference delta low high')
 print('COMPLETE',len(W))
if __name__=='__main__':main()
