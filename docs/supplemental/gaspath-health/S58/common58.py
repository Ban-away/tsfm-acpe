from common55 import *
import common55 as r55
import monitor55 as q
out=Path('reports/s58_codex')
work=Path('runs/s58_codex')
assert not sys.flags.optimize
def start(deep=False):
    assert old.sig(out/'protocol.md')=='d02dd65b2662b5fb8718f2ac2e0bba458eaf6a436d25c5f6a4a8abc1ae6ecef2'
    src=setup(deep)
    assert (R/'VERIFIED').exists()
    q.sealed()
    return src
def path(tag,k):return work/(tag+'_'+k+'.npz')
def stamp():
    return old.sig(out/'protocol.md',out/'common58.py',out/'internal58.py',s.R/'frozen.npz',R/'sealed.npz')
def read(tag,k,ix):
    with np.load(path(tag,k)) as z:
        assert str(z['src'])==stamp() and np.array_equal(ix,z['idx'])
        assert str(z['key'])==k and str(z['tag'])==tag
        y=z['y']
        assert y.shape==(len(ix),30,3) and np.isfinite(y).all()
        return y,z['stats']
def table(name,rows,cols):
    f=pd.DataFrame(rows,columns=cols.split())
    assert len(f)>0 and f.notna().all().all() and np.isfinite(f.select_dtypes('number')).all().all()
    f.to_csv(out/(name+'.csv'),index=False,float_format='%.15g')
if __name__=='__main__':
    start(True)
    check_partition()
    print('SIGNATURE OK')


def raw(m,a):
    if m not in changed:
        with np.load(old.R/(m+'.npz')) as f:return f['original'][:,a['fit']]
    net=np.empty((2,len(a['fit']),30,3),'f')
    cnt=np.zeros(len(a['fit']),int)
    for k in range(4):
        ix,y,ch=s.s51.read_fold(k,m,a)
        assert np.array_equal(ix,np.flatnonzero(a['fold']==k)) and max(ch[8:])<.003
        net[:,ix]=y[0]
        cnt[ix]+=1
    assert (cnt==1).all()
    return net
