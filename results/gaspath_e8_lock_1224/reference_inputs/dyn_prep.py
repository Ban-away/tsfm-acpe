import h5py,numpy as np,json,sys,hashlib
from pathlib import Path
for fam in sys.argv[1:]:
 nc=fam.startswith("DS")
 path=next(Path("../data/N-CMAPSS/data_set").glob("N-CMAPSS_"+fam+"*.h5")) if nc else Path("../data/AGTF30/AGTF30_"+fam+".h5")
 rows=json.load(open(fam+".json"))
 with h5py.File(path) as h:
  assert [h["X_s_var"][i] for i in [13,3,1,8,11]]==[b"Wf",b"T50",b"T30",b"Ps30",b"Nf"]
  assert list(h["W_var"][:])==[b"alt",b"Mach",b"TRA",b"T2"]
  if not nc:assert h["X_a_var"][10]==b"N1_target"
  X=[];Y=[];info=[]
  for sp in ['dev','test']:
   w=h['W_'+sp][:];y=h['X_s_'+sp][:];a=h['A_'+sp][:]
   if not nc:req=h['X_a_'+sp][:,10]
   for part,split,u,c,b,n,hs,ph,elapsed in rows:
    if split!=sp:continue
    assert (a[b:b+n][:,[0,1,3]]==[u,c,hs]).all()
    assert hashlib.sha256(w[b:b+n].tobytes()).hexdigest()==ph
    start=b+127
    ends=np.arange(start,b+n,60)
    sl=ends[:,None]+np.arange(-127,1)
    xx=w[sl][:,:,[0,1,3,2]].copy()
    if not nc:xx[:,:,3]=req[sl]
    X.append(xx.transpose(0,2,1).astype("f"))
    Y.append(y[ends][:,[13,3,1,8,11]].astype("f"))
    info.extend([part,u,c,hs,elapsed,j-b] for j in ends)
   del w,y,a
 X=np.vstack(X);Y=np.vstack(Y);info=np.array(info)
 assert np.isfinite(X).all() and np.isfinite(Y).all()
 np.savez(fam+".tmp.npz",X=X,Y=Y,info=info)
 Path(fam+".tmp.npz").rename(fam+".npz")
 print(fam,X.shape,np.bincount(info[:,0].astype(int)),flush=True)
