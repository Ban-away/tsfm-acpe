"""Audit only the original 75 segments. Full-window shifts are imposed after eligibility."""
from matched37 import *
from common36 import data
from alarm36 import limit
def main():
 m,_=minute()
 d=data();a=np.load('runs/s26_codex/aligned.npz')
 old=np.load('runs/s34_codex/sample.npz');ix=old['ix'][old['p']<3]
 ticks=a['t'][ix]-320;phase=a['f'][ix];g=a['g'][ix]
 orig=d['p']<3
 assert np.array_equal(phase,d['p'][orig]) and np.array_equal(g,d['g'][orig])
 assert np.all(ticks[1:]-ticks[:-1]>=160)
 for k in [0,1]:
  assert max(ticks[phase==k])+416<=min(ticks[phase==k+1])
  assert not set(g[phase==k])&set(g[phase>k])
 minute_ts=m.index.to_numpy(dtype='datetime64[m]').astype(int)
 end=a['end'][a['i'][ix]]
 assert (end>=ticks+416).all()
 pos=(ticks[:,None]+np.r_[np.arange(0,416,60),415])//60
 j=np.searchsorted(minute_ts,pos)
 assert (minute_ts[j]==pos).all() and m.usable.values[j].all() and np.all(m.segment.values[j]==g[:,None])
 # Reconstruct 416-s targets directly from the archive and perturb the physical time series.
 errs=np.zeros(6);seen=np.zeros(len(ix),int);ref=d['x'][orig];truth=d['y'][orig]
 for path in sorted(Path('runs/s23_codex/monthly').glob('??????.npy')):
  x=np.load(path,mmap_mode='r')
  pick=np.flatnonzero((ticks+415>=x[0,0])&(ticks+415<=x[-1,0]))
  if 'suffix' in locals():x=np.concatenate([suffix,x])
  suffix=np.array(x[-420:]);t=x[:,0].astype(int)
  for i in range(0,len(pick),160):
   u=pick[i:i+160];j=np.searchsorted(t,ticks[u])
   block=x[j[:,None]+np.arange(416)]
   assert np.array_equal(block[:,:,0],ticks[u,None]+np.arange(416))
   scale=np.sqrt((block[:,:,7:9].mean(2)+273.15)/288.15)
   nx=block[:,:,5]/scale;pp=block[:,:,6]*1000
   avg=block[:,:,-8:].mean(2)
   seq=np.stack([block[:,:,2],nx,pp,avg],axis=2)
   def generate(v):
    z=v-v[:,312:320].mean(1,keepdims=True)
    y=z[:,-16:,1:].mean(1)
    z[:,320:,1:]=0
    return z,y
   z,y=generate(seq);seen[u]+=1
   full=seq.copy()
   full[:,:,1]+=20;full[:,:,2]+=5
   full[:,:,3]=(block[:,:,-8:]+1).mean(2)
   w,yt=generate(full)
   last=seq.copy();last[:,-16:]=full[:,-16:]
   l,yl=generate(last)
   diff=[abs(z.astype('f')-ref[u]).max(),abs(y-truth[u]).max(),abs(w-z).max(),abs(yt-y).max(),abs(z-l).max(),abs(yl-y-[20,5,1]).max()]
   errs=np.maximum(errs,diff)
 assert (seen==1).all() and errs.max()<1.e-8,errs
 pd.DataFrame([[len(ix),*errs]],columns='windows input_error target_error constant_input constant_target step_input step_target_error'.split()).to_csv(D/'translation.csv',index=False,float_format='%.12g')
 rem=(60-(ticks+416)%60)%60
 assert set(rem)=={0,20,40} and np.all(rem<=end-ticks-416)
 delay=[]
 for k in range(3):
  z=phase==k
  delay.append([k,len(set(g[z])),sum(z),*(sum(rem[z]==w) for w in [0,20,40]),sum((end-ticks-416)[z]>0),max((end-ticks-416)[z])])
 pd.DataFrame(delay,columns='phase groups windows aligned lag20 lag40 later_selection max_delay'.split()).to_csv(D/'availability.csv',index=False)
 # Check condition and fixed transfer from calibration and the maximum-change scoring.
 root=Path('runs/s36_codex')
 r=truth-np.load(root/'physical.npz')['state'][orig]
 s=np.load(root/'scales.npz')['condition'][orig]
 rows=[]
 for name,v in [('fixed',np.ones_like(s)),('condition',s)]:
  c=phase==1;t=phase==2
  q,b=limit(r[c]/v[c],g[c])
  z=abs(r)/v/q
  for name2,flag in [('all',t),('strong',t&d['hi'][orig]),('aligned',t&(rem==0)),('other',t&(rem!=0))]:
   zz=(z[flag].max(1)>b)
   row=pd.Series(zz).groupby(g[flag]).mean()
   rows.append([name,name2,len(zz),len(row),sum(zz),zz.mean(),row.mean()])
 pd.DataFrame(rows,columns='rule subset windows groups alarms pooled segment'.split()).to_csv(D/'recalculated.csv',index=False,float_format='%.10f')
 # Optional protected lookup of two event intervals, provided as local time, half open.
 import os
 if 'CASE_WINDOWS' in os.environ:
  pairs=[]
  for n,dates in enumerate(json.loads(os.environ['CASE_WINDOWS'])):
   u,v=np.asarray(dates,dtype='datetime64[s]').astype(int)
   assert u<v
   hit=(ticks<v)&(ticks+416>u)
   before=ticks[ticks+416<=u]+416
   print('case',n,'prior delay',u-before.max())
   pairs.append([n,*[sum(hit&(phase==k)) for k in range(3)]])
  pd.DataFrame(pairs,columns='case_number fit calibration evaluation'.split()).to_csv(D/'events.csv',index=False)
 print('checked',len(ticks),errs)
if __name__=='__main__':main()
