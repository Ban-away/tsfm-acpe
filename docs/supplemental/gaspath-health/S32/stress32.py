from reference32 import *
def main():
 h=lock('stress');folder=Path('runs/s31_codex')
 x=dict(np.load(folder/'extend.npz'));s=np.load(folder/'short.npz')
 d=np.load('runs/s21_codex/base.npz');v=np.load(folder/'estimates.npz')
 G=np.flatnonzero(s['long']);g=x['g'];step=x['step'];q=x['q']
 t0=np.flatnonzero(step==0)[G]
 sel=np.flatnonzero(np.isin(g,G)&(step*65-65>=1499)&(x['period']==2))
 group=np.searchsorted(G,g[sel]);event=g[np.searchsorted(q,x['t'])]
 weights=pd.read_csv(D/'anchor_weights.csv');pair=np.column_stack([sel-1,sel])
 ix=t0[:,None]+np.arange(20);first=np.flatnonzero(d['step']==0)[:,None]+np.arange(48)
 src=pd.read_csv(D/'bound.csv').query("onset==12 and ramp==0 and rule=='own'").set_index('method')
 # Verify alignment of both time grids against archived minute indices, including current samples.
 idx=np.load('runs/sec_v5/base.npz')['q'][d['ids'][first]]
 assert np.array_equal(idx,x['minute'][t0,None]+59+np.arange(48)*30+29)
 assert np.array_equal(x['minute'][ix],x['minute'][t0,None]+65*np.arange(20))
 j=x['minute'][pair]-x['minute'][t0[group],None]
 assert np.array_equal(j,step[pair]*65)
 rows=[];over=[];checks=[]
 for tag in ['day','plain_c25','plain_c40','constant_c40','random_c40','raw_c40']:
  cut=src.loc[tag,'cut']
  if tag!='day':
   name,c=tag.split('_');limit=int(c[1:])/100
   u=weights.query("method==@name+'_20_fit'").weight.to_numpy();u/=u.sum()
   z=x['y']-v[name];F=z[ix]
  def replay(amp):
   def signal(t):
    return amp*(np.clip((t-h0*60+.5)/(ramp*60),0,1) if ramp else (t>=h0*60))
   def avg(k,length):
    return signal(k[...,None]+np.arange(length)).mean(-1)
   if tag=='day':
    a=avg(59+np.arange(48)*30,30);ref=(d['r'][first]+a).mean(1)
    return x['y'][pair]+avg(j,64)-ref[group,None]
   B=F+avg(np.arange(20)*65,64);early=B[:,:10].mean(1)
   ref=early+np.clip(B@u-early,-limit,limit)
   return z[pair]+avg(j,64)-ref[group,None]
  for h0,ramp in [(k,0) for k in [0,3,9,11,12,15,21,27]]+[(k,r) for k in [3,9] for r in [6,18]]:
   pick=j[:,0]>=(h0+ramp)*60;gp=group[pick];rest=g[sel[pick]]!=event
   pre=signed(replay(0)[pick]);bg=abs(pre)>cut
   for amp in [.5,1.,2.,4.]:
    a=replay(-amp)[pick];b=replay(amp)[pick]
    lo=(~bg)&(signed(a)<-cut);hi=(~bg)&(signed(b)>cut)
    gain=(b[:,1]-a[:,1])/(2*amp)
    assert min(gain)>-1e-6 and max(gain)<1.000001
    v0=np.column_stack([bg,.5*lo+.5*hi,lo&hi,gain,lo,hi])
    out=by(v0,gp)
    rows.append([tag,h0,ramp,amp,len(out),len(gp),*out.mean(0),*by(v0[rest],gp[rest]).mean(0)])
    if h0==12 and ramp==0 and amp==2:
     err=max(abs(out.mean(0)[:4]-src.loc[tag,['background','added','both','retention']].to_numpy()))
     assert err<1e-7,err
     checks.append([tag,err])
 write('stress',rows,'method onset ramp amp groups positions background added both retention negative positive rest_background rest_added rest_both rest_retention rest_negative rest_positive')
 write('stress_check',checks,'method maximum_error')
 print('complete')
if __name__=='__main__':main()
