from recover31 import *
def main(worker):
 hold=lock('xcontrol'+str(worker));d=dict(np.load(R/'extend.npz'))
 ix=np.flatnonzero(d['loc']==-1);X=d['x'][ix]
 flat=np.broadcast_to(X.mean(1,keepdims=True),X.shape).copy()
 records=[]
 for tag in ['plain','random1','random2','random3'][worker::2]:
  rd=0 if tag=='plain' else int(tag[-1]);mode='plain' if rd==0 else 'tangent'
  f=R/('rec_'+tag+'.npz')
  key=sig(__file__,D/'recover31.py',D/'cap.md',R/'extend.npz',f)
  name='ctr_'+tag
  if (R/(name+'.npz')).exists():
   u=np.load(R/(name+'.npz'));assert str(u['key'])==key
   records.append([tag,len(ix),16,float(u['err'])]);continue
  net=net21(rd)
  with torch.no_grad():
   j=np.flatnonzero(d['loc']>=0)[:16];z=d['x'][j]
   v=represent(net,z,mode,base=np.broadcast_to(z.mean(1,keepdims=True),z.shape).copy())[0].cpu().numpy()
   prior=np.load(f)['features'][d['loc'][j]]
   err=np.max(abs(prior-v))
   assert err<.0002,err
   F=np.vstack([represent(net,X[t:t+96],mode,base=flat[t:t+96])[0].cpu().numpy() for t in range(0,len(X),96)])
  assert np.isfinite(F).all() and len(F)==len(ix)
  save(name,key=key,features=F,ix=ix,err=err)
  records.append([tag,len(ix),16,err])
  del net
  print('done',tag,len(ix),err,flush=True)
 write('controls'+str(worker),records,'method new_windows probes difference')
 print('COMPLETE',worker)
if __name__=='__main__':main(int(sys.argv[1]))
