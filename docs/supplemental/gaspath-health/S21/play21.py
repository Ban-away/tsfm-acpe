from adapt21 import *
from trials21 import shift_key
@torch.inference_mode()
def play(worker):
 lock=guard('play'+str(worker))
 d=load();tr=np.load(R/'trials.npz');j0=tr['j'];p=tr['p'];ix=np.flatnonzero((d['period']>0)&(d['step']>=48))
 assert (d['step'][j0]>=96).all()
 P=device(p.astype('f'));j=device(j0)
 assert (d['grp'][j0-48]==d['grp'][j0]).all()
 c=None;checks=[]
 for num,(rd,mode,sd) in enumerate(jobs()):
  if num%2!=worker:continue
  name=tag(rd,mode,sd);file=R/('play_'+name+'.npz')
  sig=hashlib.sha256((R/(name+'.pt')).read_bytes()+Path(__file__).read_bytes()+p.tobytes()+j0.tobytes()).hexdigest()
  if file.exists():
   with np.load(file) as h:
    assert h['sig']==sig
    checks.append([name,*h['checks']])
   continue
  if c is None or rd!=cur:c=Context(d,rd);cur=rd
  ck=torch.load(R/(name+'.pt'),map_location='cuda',weights_only=True)
  assert ck['sig']==digest(c)
  m=Memory(mode).cuda().eval();m.load_state_dict(ck['state'])
  with np.load(R/(name+'.npz')) as z:
   pred=np.zeros(len(d['Y']));pred[z['j']]=z['pred']
  u=allpred(m,c,device(ix[::31]));err=abs(u-pred[ix[::31]]).max()
  assert err<5e-5
  rows={};w0=0.;w1=0.
  for amp in [-4,-2,2,4]:
   chunks=[]
   for start in range(0,len(j),768):
    k=j[start:start+768];s=P[start:start+768]
    if m.dyn:
     weights=m.weight(c,k)
     if amp==4:
      w0=max(w0,float(abs(weights.sum(2)).max()))
      w1=max(w1,float(abs((weights*c.t).sum(2)).max()))
     vals=c.z[k[:,None]+c.lag]+amp*s[:,:48]
     mem=(weights*vals[:,None,:]).sum(2)
    else:mem=None
    chunks.append(m.output(c,k,mem))
   rows[shift_key(amp)]=torch.cat(chunks).cpu().numpy()
  plate=(p[:,:48]==1).all(1);slope=np.max(abs(np.diff(p[:,:48],n=2)),axis=1)<1e-10
  err1=np.max(abs(rows['p4'][plate]-pred[j0[plate]]))
  err2=np.max(abs(rows['p4'][slope]-pred[j0[slope]]))
  if mode not in ('level',):assert err1<1.e-4
  if mode not in ('level','demean'):assert err2<1.e-4
  vals=[err,w0,w1,err1,err2]
  cache('play_'+name,sig=sig,checks=vals,**rows);checks.append([name,*vals])
  print('done',name,*np.round(vals,7))
 write('playcheck'+str(worker),checks,'model reload_error weight_sum time_moment plateau_shift affine_shift')
 print('COMPLETE',worker)
if __name__=='__main__':play(int(sys.argv[1]))
