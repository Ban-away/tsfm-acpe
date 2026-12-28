from assess23 import *
def main():
 guard=lock('sensitivity');m=[];rows=[]
 for h in (32,96):
  a,ix,w,g,f,y,X,p=samples(h)
  prev=history(w)[:,0]==1
  step=w[:,67,0]-w[:,63,0]
  start=w[:,56:64].mean(1)
  diff=losses(y,p['triple'])-losses(y,p['power'])
  for tol in (100,250,500):
   units=[]
   for s in np.unique(g[f==2]):
    i=np.flatnonzero((g==s)&prev);j=np.flatnonzero((g==s)&~prev)
    pairs=[]
    for u in i:
     for v in j:
      dp=abs(start[u,1]-start[v,1]);dt=abs(start[u,6]-start[v,6])
      if abs(step[u]-step[v])<.1 and dp<=tol and dt<=2:pairs.append((dp/tol+dt/2,u,v))
    used=set()
    for cost,u,v in sorted(pairs):
     if u in used or v in used:continue
     used.update([u,v]);units.append((s,u,v))
   if not units:continue
   ids,left,right=np.array(units).T
   for jj,label in [(2,'mean'),(3,'local'),(4,'probe')]:
    x=meanby(diff[left,jj],ids);v=meanby(diff[right,jj],ids)
    m.append([h,tol,label,len(units),*ci(x,v)])
  for name in ['physics','triple','power','difference','plain']:
   loss=losses(y[f==2],p[name][f==2]);group=g[f==2]
   for j,label in [(2,'mean'),(3,'local'),(4,'probe')]:
    z=loss[:,j];q=meanby(z,group)
    rows.append([h,name,label,z.mean(),np.median(z),q.mean(),np.median(q),q.max(),(q.sum()-q.max())/(len(q)-1)])
 if m:write('matched',m,'seconds power_band target pairs segments lower prior quiet contrast low high')
 write('sensitivity',rows,'seconds model target pooled median_event segment_mean median_segment worst_segment omit_worst')
 print('COMPLETE',len(m))
if __name__=='__main__':main()
