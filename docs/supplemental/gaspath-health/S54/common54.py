"""S54 frozen split, cache provenance and a single, fixed terminal-history design."""
from pathlib import Path
import fcntl,sys
import numpy as np
import pandas as pd
import common51 as s51
import common52 as s52
import common49 as s49
from common51 import old,pre,tags,keys,controls,seeds,families,select,inputs,changed
from fit46 import pieces,blockcols
from transfer46 import predict
D=Path('reports/s54_codex')
R=Path('runs/s54_codex')
protocol='d7c0e23f316acf87ab8066e1bd9627ce550695a629e15534aa2655ff2a62cc19'
extra=('history_tail','last_tail')
jobs=keys+extra
linear=controls[:4]
summary=controls[4:]
channels=('speed','pressure','temp','joint')
primary=('first96','active480')
def lock(label):
    lk=(R/(label+'.lock')).open('a')
    fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lk

def save(path,**data):
    assert not path.exists()
    temp=path.with_suffix('.part.npz')
    np.savez(temp,**data)
    temp.replace(path)

def write(name,rows,cols):
    frame=pd.DataFrame(rows,columns=cols.split())
    assert len(frame)>0 and frame.notna().all().all()
    assert np.isfinite(frame.select_dtypes('number')).all().all()
    tmp=D/(name+'.tmp')
    frame.to_csv(tmp,index=False,float_format='%.13g')
    tmp.replace(D/(name+'.csv'))



def installed():
    assert not sys.flags.optimize and old.sig(D/'protocol.md')==protocol
    assert keys==changed+tuple(f+str(s) for f in ('tcn','gru') for s in (42,123,789))
    assert linear==('common','history','last','tail') and len(jobs)==12
    assert seeds==(42,123,789) and tuple(old.amp)==(20.,5.,1.)

def signature():
    return old.sig(*(D/f for f in ('protocol.md','common54.py','prepare54.py','fit54.py')),
                   old.OD/'fit46.py',old.OD/'transfer46.py',old.D/'learner47.py',
                   old.D/'heads47.py',s51.D/'common51.py',s51.D/'fit51.py',s49.D/'common49.py')

def inputs_signature():
    return old.sig(s51.R/'design.npz',s51.R/'frozen.npz',s51.D/'dynamic.csv',
        old.O/'episodes.npz',old.O/'offset.npz',Path('runs/s45_codex/path.npz'),
        *(old.R/f'fold{i}.npz' for i in range(4)),
        *(s51.foldpath(i,m) for m in changed for i in range(4)),
        *(s49.runfile(t,m) for m in changed for t in tags),
        *(old.R/(m+'.npz') for m in keys[4:]),
        *(old.R/f'{m}_fold{i}.pt' for m in keys[4:] for i in range(5)),
        *(old.R/('head_'+m+'.npz') for m in keys[4:]+('last','tail')),
        *(old.R/('base_'+t+'.npz') for t in tags))

def ready(deep=False):
    installed()
    with np.load(R/'prepared.npz') as f:
        assert str(f['signature'])==signature()
        if deep:assert str(f['source'])==inputs_signature()
        return str(f['source'])
def fitfile(name):return R/('fit_'+name+'.npz')
def stamp():
    return old.sig(R/'prepared.npz')
def readfit(name):
    with np.load(fitfile(name)) as f:
        assert str(f['key'])==name and str(f['source'])==stamp()
        assert f['beta'].shape==(3,30,{'history_tail':142,'last_tail':63}.get(name,64))
        assert np.isfinite(f['beta']).all() and float(f['error'])<1.e-7
        return dict(f)
def seal_hash():
    return old.sig(R/'prepared.npz',*(fitfile(k) for k in jobs))
def frozen(deep=False):
    ready(deep)
    with np.load(R/'frozen.npz') as f:assert str(f['seal'])==seal_hash()

def fitted_data():
    a=s51.fit_data()
    with np.load(R/'prepared.npz') as q:
        a['long']=q['long']
        assert np.array_equal(a['h'][:,-16:],q['tail'])
    return a

def eval_data(d,ix):
    dd={k:d[k][ix] for k in ('x','driver','c')}
    a,h,z,v,y=pieces(dd)
    ans=dict(a=a,long=h,z=z,v=v,y=y,h=inputs(d,ix),g=d['g'][ix])
    assert np.array_equal(ans['h'][:,-16:],dd['x'][:,304:320,1:]-dd['driver'][:,304:320,:])
    return ans

def design(a,net,j,key):
    # [38 common history, 16 own samples, optional extra history] and [7 power, 2 branch outputs].
    h,z=blockcols(a['a'],None,a['z'],a['v'],j,None,'common')
    t=a['h'][:,304:320,j]
    assert t.shape==(len(h),16) and h.shape[1]==38 and z.shape[1:]==(30,7)
    h=np.c_[h,t]
    if key=='history_tail':h=np.c_[h,a['long']]
    elif key=='last_tail':h=np.c_[h,t[:,-4:].mean(1)]
    elif key in keys:
        assert net.shape==(2,len(h),30,3)
        z=np.concatenate([z,net[:,:,:,j].transpose(1,2,0)],2)
    else:assert key=='tail'
    assert np.array_equal(h[:,38:54],t) and np.isfinite(z).all()
    return h,z
def apply(a,net,key,beta):
    return np.stack([predict(*design(a,net,j,key),beta[j]) for j in range(3)],axis=-1)
def fixed_net(tag,ix,key):
    if key in changed:
        net,checks=s49.get(tag,key,ix)
        assert np.isfinite(checks).all()
    else:
        with np.load(old.R/(key+'.npz')) as f:net=f[tag][:,ix]
    assert net.shape==(2,len(ix),30,3) and np.isfinite(net).all()
    return net

def old_beta(key):
    if key in changed:return s51.coefs(key)[0][0]
    with np.load(old.R/('head_'+key+'.npz')) as f:return f['beta']
def sample13(n):return np.linspace(0,n-1,13,dtype=int)
