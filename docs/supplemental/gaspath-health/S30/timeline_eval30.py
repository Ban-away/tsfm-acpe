"""Coupled clock onsets, background and retention in the same trials."""
from paired30 import *
from replay30 import consecutive,innovation,track
def main():
 lock=guard('time_eval')
 a,s,Y,base,H,p=build()
 pred=pool(a,s,Y,base,p)['paired']
 d=data();x=Design(d);ii,g,prof,hist=x.rows[72];j=x.j
 idx=np.searchsorted(a['i'],j);loc=idx[ii]
 e=(Y-pred)[idx];k=threshold(e,x.c)
 raw=e[ii];all_fast=[];signs=[]
 for worker in (0,1):
  with np.load(R/f'timeline{worker}.npz') as u:
   assert np.array_equal(u['ids'],loc[:,:144].ravel()) and np.allclose(u['raw'],raw[:,:144].ravel(),atol=1.e-7)
   e1=raw.copy();e1[:,:144]=u['new'].reshape(len(g),144)
   all_fast.append(e1);signs.append(float(u['shift'])/2)
  assert np.allclose(prof[:144],(np.arange(144)+.5)/144)
 trials=[];curves=[];time=[]
 take=[0,5,11,23,47,71,95,119,143,144,149,155,167,191,239,287,288,289,293,299,311,335]
 for name,b,w in chain(methods(d,j),extension(d,j)):
  if name not in ('split','odd','odd_only','old_strict','fixed','rolling','old_bounded','dridge'):continue
  y=x.raw(b,w);z=x.score(y);q=x.cutoff(z);mult=threshold(np.maximum(abs(z)/q,abs(e)/k),x.c)
  effect=prof[None]-(w[ii]*hist).sum(-1)
  tracking=innovation(effect)
  for t in take:
   val=by(np.column_stack([effect[:,t],tracking[:,t],np.mean([abs(v[:,t]-raw[:,t]) for v in all_fast],axis=0)]),g)
   curves.append([name,(t+1)/2,prof[t],*val.mean(0)])
  for rule in ('long','short','parallel','adjusted'):
   scale=mult if rule=='adjusted' else 1.
   short=rule!='long';long=rule!='short'
   orig=((abs(raw)>k*scale)&short)|((abs(z[ii])>q*scale)&long)
   hits=[];wrong=[]
   for sign,nf in zip(signs,all_fast):
    score=consecutive(y[ii]+sign*2*effect,y[ii[:,0]-1])
    pos=((nf*sign>k*scale)&short)|((score*sign>q*scale)&long)
    neg=((nf*sign< -k*scale)&short)|((score*sign< -q*scale)&long)
    hits.append(pos&~neg&~orig);wrong.append(neg&~orig)
   vals=np.stack(hits)
   out=[]
   for u,v in [(0,144),(144,288),(288,336)]:
    hit=vals[:,:,u:v];rev=np.stack(wrong)[:,:,u:v];quiet=~orig[:,u:v]
    a0=by(np.column_stack([quiet.mean(1),hit.mean((0,2)),hit.all(0).mean(1),hit.any(2).mean(0),
       hit.any(2).all(0),rev.any(2).mean(0),rev.mean((0,2))]),g)
    trials.append([name,rule,u//2,len(g),len(a0),*a0.mean(0),*ci(a0[:,2])])
   first=np.where(vals[:,:,:288].any(2),np.argmax(vals[:,:,:288],2)+1,289)
   # Report unconditional cumulative detection. Do not assign arbitrary onset to missed trials.
   levels=by(np.mean(first[:,:,None]<=np.array([24,48,96,144,156,192,288])[None,None],axis=0),g)
   time.append([name,rule,len(g),len(levels),*levels.mean(0)])
 write('timelines',trials,'method rule start_hour trials groups clean hit both anyhit both_any reverse any_reverse_share low high')
 write('delays',time,'method rule trials groups h12 h24 h48 h72 h78 h96 h144')
 write('curves',curves,'method hour input monitored tracked abs_fast_c')
 print('COMPLETE timeline statistics')
if __name__=='__main__':main()
