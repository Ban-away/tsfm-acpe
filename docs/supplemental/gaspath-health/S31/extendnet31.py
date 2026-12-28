from recover31 import *
def main(worker):
 hold=lock('xnet'+str(worker));d=dict(np.load(R/'extend.npz'))
 ix=np.flatnonzero(d['loc']==-1)[worker::2];X=d['x'][ix]
 flat=np.broadcast_to(X.mean(1,keepdims=True),X.shape).copy()
 key=sig(__file__,D/'recover31.py',D/'early.md',R/'extend.npz')+str(worker)
 name='extnet'+str(worker)
 if (R/(name+'.npz')).exists():
  assert str(np.load(R/(name+'.npz'))['key'])==key
  return
 net=net21(0)
 with torch.no_grad():
  j=np.flatnonzero(d['loc']>=0)[worker::2][:16];z=d['x'][j]
  v=represent(net,z,'tangent',base=np.broadcast_to(z.mean(1,keepdims=True),z.shape).copy())[0].cpu().numpy()
  prior=np.load(R/'rec_tangent.npz')['features'][d['loc'][j]]
  err=np.max(abs(prior-v));assert err<.0002,err
  F=np.vstack([represent(net,X[t:t+96],'tangent',base=flat[t:t+96])[0].cpu().numpy() for t in range(0,len(X),96)])
 assert np.isfinite(F).all() and len(F)==len(ix)
 save(name,key=key,features=F,ix=ix)
 write(name,[[worker,len(ix),len(j),err]],'worker new_windows probes difference')
 print('COMPLETE',worker,len(ix),err)
if __name__=='__main__':main(int(sys.argv[1]))
