from common31 import *
def main():
 h=lock('event');d=np.load('runs/sec_v5/base.npz');x=np.load(R/'extend.npz')
 k=int(x['t']);u=d['s'];q=d['q'];s=np.r_[0,np.flatnonzero(np.diff(u))+1];e=np.r_[s[1:]-1,len(u)-1]
 y=d['y'];a=d['x'];z=np.column_stack([y[:,0],a[:,1],y[:,1:3],d['aux'][:,:2],a[:,2:4],y[:,3:]+y[:,:1]])
 M=pd.read_pickle('runs/sec_v4/minmask.pkl')
 p=np.load(R/'short.npz')['period'][np.load(R/'short.npz')['start']]
 c=np.where((q[s]-63<=k)&(q[e]>=k))[0].item()
 assert k-q[s[c]]+63==844
 evt=[];scan=[];tally=[];comp=[]
 def difference(T,n):
  v=(T[2*n:]-2*T[n:-n]+T[:-2*n])/n
  return v
 for num in range(len(s)):
  left=q[s[num]]-63;right=q[e[num]]+1
  assert M.usable.values[left:right].all() and (M.segment.values[left:right]==u[s[num]]).all()
  W=z[left:right]
  if len(W)<120:continue
  # The fields used for scanning are complete. Missing auxiliary values need not enter the scan.
  assert np.isfinite(W[:,[0,1]+list(range(8,16))]).all()
  T=np.vstack([np.zeros((1,16)),np.cumsum(W,axis=0)])
  if num==c:
   for n in (20,30,60):
    d0=difference(T,n);points=left+n+np.arange(len(d0))
    keep=(points<=k-180)&(abs(d0[:,1])<=50)
    rising=np.where(keep)[0][np.argmax(d0[keep,0])]
    for lab,ix in [('rise',rising),('drop',k-left-n)]:
     row=d0[ix];v=row[8:]
     test=W[ix+n:ix+2*n].mean(0)-W[ix:ix+n].mean(0)
     assert np.max(abs(test-row))<1.e-6
     evt.append([n,lab,int(points[ix]-k),*row[:8],v.min(),v.max(),sum(np.sign(v)==np.sign(row[0]))])
   for name,i,j in [('initial',-780,-750),('high',-600,-60),('near',-60,0),('after',60,180)]:
    now=z[k+i:k+j].mean(0)-z[k+60:k+180].mean(0)
    comp.append([name,i,j,*now[:8]])
  v=difference(T,60);match=abs(v[:,1])<=50
  for limit in (5,10,15):
   up=np.where(match&(v[:,0]>=limit)&(v[:,8:].min(1)>0))[0]
   dn=np.where(match&(v[:,0]<=-limit)&(v[:,8:].max(1)<0))[0]
   def paired(a,b):
    if not len(a) or not len(b):return False
    return np.any(np.searchsorted(b,a+180)<np.searchsorted(b,a+1441))
   tally.append([int(p[num]),limit,int(match.any()),int(len(up)>0),int(len(dn)>0),int(paired(up,dn)),int(paired(dn,up)),int(num==c and paired(up,dn))])
 G=np.asarray(tally)
 for j in (0,1,2):
  for amp in (5,10,15):
   A=G[(G[:,0]==j)&(G[:,1]==amp)]
   scan.append([j,amp,len(A),*A[:,2:].sum(0)])
 write('event',evt,'width edge relative_min delta_temp delta_power delta_speed delta_pressure delta_supply delta_vane delta_inlet delta_proxy lowest highest concordant')
 write('event_context',comp,'state from_min to_min delta_temp delta_power delta_speed delta_pressure delta_supply delta_vane delta_inlet delta_proxy')
 write('event_scan',scan,'fold amplitude eligible load_matched rising falling rise_fall fall_rise includes_case')
 print('COMPLETE events')
if __name__=='__main__':main()
