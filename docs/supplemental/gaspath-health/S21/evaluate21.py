from base21 import *
from trials21 import shift_key
modes=['static','level','demean','trend','external','light','random']
amps=[-4,-2,2,4]
def get(d):
 B=np.load(R/'simple.npz');j=B['ix']
 raw={k:B[k] for k in ['fixed','rolling','mix25','kernel','kernel_trend']}
 play={k:{v:B[k+'_'+shift_key(v)] for v in amps} for k in raw}
 for k in modes:
  tags=[f'0_{k}_{sd}' for sd in seeds] if k!='random' else [f'{rd}_trend_{sd}' for rd,sd in enumerate(seeds,1)]
  outs=[];shifts=[]
  for tag in tags:
   with np.load(R/(tag+'.npz')) as z:
    assert np.array_equal(z['j'][d['period'][z['j']]>0],j)
    outs.append(z['pred'][d['period'][z['j']]>0])
   shifts.append(dict(np.load(R/('play_'+tag+'.npz'))))
  raw[k]=np.mean(outs,0);play[k]={v:np.mean([s[shift_key(v)] for s in shifts],0) for v in amps}
 return j,raw,play
def consecutive(v):
 u=np.minimum(abs(v[...,1:]),abs(v[...,:-1]))*np.sign(v[...,1:])*(np.sign(v[...,1:])==np.sign(v[...,:-1]))
 return np.concatenate([np.zeros_like(v[...,:1]),u],axis=-1)
def evaluate(d,j,raw,play,pre=''):
 tr=dict(np.load(R/'trials.npz'));a=tr['a'];pos=tr['j'];p=tr['p'];k=tr['k']
 idx=np.searchsorted(j,pos);assert np.array_equal(j[idx],pos)
 g=d['grp'][j];cal=d['period'][j]==1;te=~cal;valid=d['step'][j]>48
 bg=[];resp=[];details=[];diff=[];traces={};statistics={};out={}
 for name,est in raw.items():
  err=d['err'][j]-est;z=consecutive(err);z[~valid]=0
  cut=np.quantile(abs(z[cal&valid]),[.99,.95],method='higher')
  if name=='fixed':fixed=cut[0]
  shifts={amp:d['err'][pos]+p[:,-1]*amp-play[name][amp] for amp in amps}
  for label,lim in [('one',cut[0]),('five',cut[1]),('same',fixed)]:
   mask=(abs(z)>lim)
   for sub,v in [('all',te),('exclude_case',te&~d['case'][j]),('moving',te&d['move'][j]),('small',te&~d['move'][j])]:
    b=v&valid;gg=g[b]
    rate=by(mask[b],gg)
    m=by(abs(err[b]),gg)
    statistics[name,label,sub,'mae']=m
    statistics[name,label,sub,'bg']=rate
    events=(mask&~((np.roll(mask,1)&(np.roll(g,1)==g)&(np.roll(z,1)*z>0))|(np.roll(mask,2)&(np.roll(g,2)==g)&(np.roll(z,2)*z>0))))
    bg.append([name,label,sub,lim,mask[cal&valid].mean(),len(gg),len(m),m.mean(),abs(err[b]).mean(),rate.mean(),mask[b].mean(),events[b].sum()*200/b.sum()])
   for hour in [0,24,72,168]:
    take=np.flatnonzero(a[:,2]==hour)
    length=hour*2+192
    ii=np.array([np.flatnonzero(k==t) for t in take])
    assert (ii.shape==(len(take),length))
    seg=a[take,3];groups=np.unique(seg);plateau=hour*2
    raw0=err[idx[ii]];orig=z[idx[ii]]
    for amp in [2,4]:
     values=[]
     for sign in [-1,1]:
      u=shifts[sign*amp][ii];score=consecutive(u)
      good=(sign*score>lim)&(abs(orig)<=lim)
      reverse=(-sign*score>lim)&(abs(orig)<=lim)
      r=(u-raw0)/(amp*sign)
      assert np.isfinite(r).all()
      plateau_score=good[:,plateau:plateau+144]
      post=reverse[:,plateau+144:]
      values.append(np.stack([r[:,plateau+1],r[:,plateau+47],r[:,plateau+143],plateau_score[:,1],plateau_score[:,47],plateau_score[:,143],plateau_score.mean(1),plateau_score.any(1),post.any(1),post.mean(1),np.max(abs(r[:,plateau+144:]),axis=1)],1))
     y=np.mean(values,0)
     for subset,b in [('all',np.ones(len(take),bool)),('shared',(a[take,4]==96)&np.isin(seg,a[a[:,2]==168,3]))]:
      u=by(y[b],seg[b])
      traces[name,label,hour,amp,subset]=u
      resp.append([name,label,hour,amp,subset,b.sum(),len(u),*u.mean(0)])
 for name in raw:
  if name=='trend':continue
  for sub in ['all','moving','small','exclude_case']:
   for metric in ['mae','bg']:
    x=statistics['trend','one',sub,metric];y=statistics[name,'one',sub,metric]
    delta=x-y
    ci=np.quantile(np.random.default_rng(2021).choice(delta,(5000,len(x))).mean(1),[.025,.975])
    diff.append([name,sub,metric,len(x),sum(delta<0),x.mean(),y.mean(),delta.mean(),*ci])
  for h in [0,24,72,168]:
   for amp in [2,4]:
    for metric,l in [('hour1',3),('hour72',5),('plateau',6),('reverse',8)]:
     x=traces['trend','one',h,amp,'all'][:,l];y=traces[name,'one',h,amp,'all'][:,l]
     delta=x-y
     ci=np.quantile(np.random.default_rng(2021).choice(delta,(5000,len(x))).mean(1),[.025,.975])
     details.append([name,h,amp,metric,len(x),sum(delta>0),x.mean(),y.mean(),delta.mean(),*ci])
 write(pre+'background',bg,'method budget subset threshold cal_rate windows segments mae pooled_mae bg pooled_bg per100h')
 write(pre+'paired',diff,'baseline subset metric segments lower trend reference delta low high')
 write(pre+'response',resp,'method budget ramp_hours amplitude subset trials segments retained1 retained24 retained72 correct1 correct24 correct72 plateau any reverse reverse_share peak_after')
 write(pre+'effects',details,'baseline ramp_hours amplitude metric segments higher trend reference delta low high')
 print('COMPLETE',pre)
if __name__=='__main__':
 lock=guard('evaluate');d=load();evaluate(d,*get(d))
