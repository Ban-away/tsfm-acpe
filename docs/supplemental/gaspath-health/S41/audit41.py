"""Separate endpoint loops for watch and cache replay. No fitting required."""
from sample41 import *
import base40 as o
def main():
 d=o.data();q=pd.read_csv(D/'watch_limits.csv')
 samples=pd.read_csv(D/'errors.csv')
 rows=[];checks=[]
 for card in [0,1]:
  a=np.load(R/f'fit{card}.npz')
  for k in a.files:
   if not k.startswith('chosen_'):continue
   name=('random_' if card else '')+k[7:]
   r=a[k];e=[]
   for i,j in zip(d['first'][45:],d['last'][45:]):e.append(np.abs(np.diff(r[i+48:j],axis=0)).mean(0))
   target=samples[(samples.method==name)&(samples.selection=='chosen')&(samples.subset=='all')][['T','N','P']].to_numpy()
   checks.append(float(abs(target-np.mean(e,0)).max()))
 assert max(checks)<1e-8
 base=d['c'][:,[0,2]];e=d['end']
 case=np.load('runs/s21_codex/base.npz')['case'];t0=times()[int(np.load('runs/s18_codex/focused_seconds.npz')['anchor'])]+28800
 watch=pd.read_csv(D/'watch.csv');inj=pd.read_csv(D/'watch_shift.csv')
 for mode in ['start','rolling','dual']:
  z=q[(q.method=='plain')&(q.reference==mode)];L={v.path:np.array([v.T,v.P]) for v in z.itertuples(index=False)}
  # v.T in the tuple is a field name
  counts=[];answers=[];local=[];neg=[];positive=0;first=0;early=0
  for u,v in zip(d['first'][45:],d['last'][45:]):
   a=base[u:v];ix=np.arange(13,len(a))
   def flags(x):
    h=np.zeros((len(ix),2),bool);l=h.copy()
    for label,b in L.items():
     if label=='start':r=x[:12].mean(0)
     else:r=np.vstack([x[s-13:s-1].mean(0) for s in ix])
     h|=(x[ix-1]-r>b)&(x[ix]-r>b)
     l|=(r-x[ix-1]>b)&(r-x[ix]>b)
    return h,l
   h,l=flags(a);old=(h|l).any(1)
   counts.append(old.mean());local.append(old.sum())
   if case[u]:
    sec=(e[u+ix]-t0)/60;pre=sec<0
    early=sum(old&pre);positive=sum(h.all(1)&pre);first=sum(pre)
    neg=sec[l.all(1)&~pre]
   if len(a)>=96:
    effect=[]
    for s in [-1,1]:
     changed=a.copy()
     for j in range(12,len(a)):
      changed[j]+=s*min(2.,2*(j-12+.5)/36)
     new=flags(changed)[0 if s>0 else 1]
     day=(ix>=49)&(ix<96)
     effect.append((~old&new.any(1))[day].mean())
    answers.append(np.mean(effect))
  w=watch[(watch.method=='plain')&(watch.reference==mode)&(watch.period=='full')].iloc[0]
  y=inj[(inj.method=='plain')&(inj.reference==mode)&(inj.period=='second')&(inj['size']==2)&(inj['shape']=='ramp')&(inj.target=='TP')].iloc[0]
  assert sum(local)==w.confirmed and abs(np.mean(counts)-w.background)<1.e-8
  assert abs(np.mean(answers)-y.added)<1.e-8 and len(answers)==26
  rows.append([mode,len(checks),max(checks),sum(local),np.mean(counts),np.mean(answers),first,early,positive,min(neg)])
 save('audit',rows,'mode replayed max_diff count equal shift_day2 earlier earlier_any earlier_up first_down')
if __name__=='__main__':main()
