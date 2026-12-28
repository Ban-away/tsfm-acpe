from base30 import *
from net23 import model,infer as original,make,torch
A=Path('runs/s26_codex')
def infer(net,u,name):
 if name=='flat':
  q=u.copy();q[:,64:,1]=q[:,56:64,1].mean(1,keepdims=True)
  return original(net,q,'power')
 return original(net,u,'power')
def main(card):
 lock=guard('second'+str(card));file=R/f'second{card}.npz'
 src=A/'aligned.npz';pl=Path('runs/s23_codex/flat.npz')
 key=sig(__file__,src,D/'seconds.md',Path('reports/s23_codex/net23.py'),pl)
 if file.exists():
  assert np.load(file)['sig']==key;print('cached',card);return
 v=np.load(src);w=v['w'][card::2];t=v['t'][card::2]
 net=model();prev=np.load(A/f'power6_{card}.npz')
 assert np.array_equal(t,prev['t'])
 H=np.full((len(w),2,768),np.nan,dtype='f')
 pred=np.full((len(w),2),np.nan);checks=[];k=[]
 # S23 flat used the boosted power key. It is not the same intervention and cannot be reused.
 for r,name in enumerate(('power','flat')):
  idx=np.flatnonzero(~np.isfinite(pred[:,r]))
  for pos in range(0,len(idx),48):
   i=idx[pos:pos+48];u=w[i];z,h=infer(net,u,name)
   H[i,r]=h;pred[i,r]=z[:,2]
   if pos%6000==0:
    b=u.copy();b[:,64:,9:]+=45;b[:,64:,4:7]-=44
    zz,hh=infer(net,b,name)
    c=u.copy();c[:,:,9:]+=2
    zc,hc=infer(net,c,name)
    a=u.copy();a[:,64:,1]=a[:,56:64,1].mean(1,keepdims=True)
    za,ha=infer(net,a,'power')
    if r==0:zf,hf=infer(net,u,'flat')
    else:zf,hf=z,h
    checks.append([len(u),np.max(abs(zz-z)),np.max(abs(hh-h)),np.max(abs(zc-z)),np.max(abs(hc-h)),np.max(abs(ha-hf)),np.max(abs(za-zf))])
    print(card,name,pos,len(idx),checks[-1],flush=True)
    assert max(checks[-1][1:])<.0002
 assert np.isfinite(pred).all() and np.isfinite(H).all()
 prior=np.max(abs(pred[:,0]-prev['v'][:,2]));mx=np.max(checks,0)
 assert prior<.0002 and mx[1:].max()<.0002,(prior,mx)
 cache('second'+str(card),H=H,p=pred,t=t,sig=key)
 write('newstate'+str(card),[[card,len(t),len(k),sum(a[0] for a in checks),prior,*mx[1:]]],'worker points shared verified original leakage hidden_leak shifted shifted_hidden flat_hidden flat')
 print('COMPLETE second',card)
if __name__=='__main__':main(int(sys.argv[1]))
