"""Only four missing T histories. Do not fit any parameters."""
from common55 import *
from fit54 import probe
from group49 import frozen,torch
import time

@torch.inference_mode()
def main(card):
    guard=lock('gpu'+str(card))
    assert card in (0,1) and torch.cuda.device_count()==1
    print('V100',card,torch.cuda.get_device_name(0),flush=True)
    source=setup()
    d=old.sample('original')
    ix=calix(d)
    late=s.select(d,'original')
    sub=s.sample13(len(ix));test=s.sample13(len(late))
    h=s.inputs(d,ix)
    assert h.shape==(7859,320,3) and np.isfinite(h).all()
    u=s.inputs(d,late[test])
    rows=[]
    for key in changed[card::2]:
        if cache(key).exists():
            v,checks=readcache(key,ix,source)
            print("CACHED",key,flush=True)
        else:
            tic=time.monotonic()
            model=frozen(changed.index(key))
            ref=model(h[sub],'native_T')
            native=abs(ref-model(h[sub])).max()
            prior=abs(s.fixed_net('original',late,key)[:,test]-model(u)).max()
            cross=0.
            for j in range(3):
                other=np.roll(h[sub],1,axis=0)
                other[:,:,j]=h[sub,:,j]
                cross=max(cross,abs(model(other)[:,:,:,j]-model(h[sub])[:,:,:,j]).max())
            assert native<.003 and prior<.003 and cross==0.,(key,native,prior,cross)
            v=np.empty((2,len(h),30,3),'f')
            for start in range(0,len(h),128):
                v[:,start:start+128]=model(h[start:start+128])
                if start%2048==0:print(key,start,round(time.monotonic()-tic,2),flush=True)
            checks=np.array([native,prior,cross,abs(v[:,sub]-ref).max()])
            assert np.isfinite(v).all() and checks.max()<.003
            s.save(cache(key),source=source,key=key,i=ix,val=v,checks=checks)
            del model
            readcache(key,ix,source)
        rows.append([key,card,len(ix),13,*checks])
        print('SAVED',key,checks,flush=True)
    for key in keys[4+card::2]:
        err=probe(key,4,h[sub],calnet(key,ix,source)[:,sub])
        rows.append([key,card,0,13,0,0,0,err])
    write('cache'+str(card),rows,'model gpu new_windows probes native_error late_error cross_error batch_error')
    print('DONE',card,torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
