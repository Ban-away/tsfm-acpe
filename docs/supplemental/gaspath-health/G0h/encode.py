"""Missing nested features only. S51 native predictions for all outer validation rows are reused."""
from pathlib import Path
import os,sys,fcntl,hashlib
import numpy as np
import common51 as s
R=Path('runs/g0h')
D=Path('reports/g0h')
TMP=Path(os.environ['GASPATH_SCRATCH'])
assert __debug__ and s.changed==('parallel_pre','rand42','rand123','rand789')


def guard(name):
    f=(R/(name+'.lock')).open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f


def save(name,**kw):
    dst=R/(name+'.npz')
    assert not dst.exists()
    tmp=TMP/dst.name
    np.savez(tmp,**kw)
    os.link(tmp,dst)


def stamp():
    return s.old.sig(D/'protocol.md',D/'encode.py',s.R/'design.npz',*(s.R/f'inputs{k}.npz' for k in range(4)),
        s.D/'forward51.py',s.prev.D/'time50.py',Path('reports/s21_codex/encode21.py'))


def verify(pos,a,stamp0):
    with np.load(R/f'net{pos}.npz') as cache:
        assert str(cache['src'])==stamp0 and str(cache['model'])==s.changed[pos]
        assert float(cache['replay'])<.003 and cache['size'].sum()==3*8719
        for k in range(4):
            ix=np.flatnonzero(a['fold']!=k)
            assert np.array_equal(cache[f'ix{k}'],ix)
            assert cache[f'out{k}'].shape==(2,len(ix),30,3)
            assert np.isfinite(cache[f'out{k}']).all()


def main(card):
    from time50 import make_predict,torch,net21,model_seeds
    assert torch.cuda.device_count()==1 and model_seeds==[42,123,789] and card in (0,1)
    lock=guard(f'encode{card}')
    a=s.fit_data()
    signature=stamp()
    with torch.inference_mode():
        for pos in (card,card+2):
            if (R/f'net{pos}.npz').exists():
                verify(pos,a,signature)
                print('Reuse',pos);continue
            key=s.changed[pos]
            model=net21(pos)
            forward=make_predict(model)
            net={};replay=0.;sizes=[]
            for k in range(4):
                tr,te,x=s.fold(k,a)
                idx,cached,checks=s.read_fold(k,key,a)
                assert np.array_equal(idx,te) and max(checks[8:])<.003
                sample=np.linspace(0,len(te)-1,13,dtype=int)
                err=float(np.max(abs(forward(a['h'][te[sample]],'native')-cached[0][:,sample])))
                assert err<.003,err
                replay=max(err,replay)
                assert np.isfinite(x).all() and x.dtype==np.float32
                # For each training window the outer and inner fold exclusions together
                # define exactly one valid map. Reuse the identical input if repeated.
                order={};unique=[];lookup=[]
                for j,h in enumerate(x):
                    label=hashlib.sha256(h.tobytes()).digest()
                    if label not in order:
                        order[label]=len(unique);unique.append(j)
                    lookup.append(order[label])
                xx=x[unique]
                assert np.array_equal(x,xx[lookup])
                out=np.concatenate([forward(xx[j:j+96],'native') for j in range(0,len(xx),96)],1)
                net[f'ix{k}']=tr
                net[f'out{k}']=out[:,lookup]
                sizes.append(len(x))
                print(key,k,len(x),len(xx),'cached validation',len(te),'replay',err,flush=True)
            save(f'net{pos}',**net,size=np.array(sizes),replay=replay,model=key,src=signature)
            verify(pos,a,signature)
            del model,forward,net
            print('sealed',key,flush=True)


if __name__=='__main__': main(int(sys.argv[1]))
