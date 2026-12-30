from common55 import *
import common55 as r55
import monitor55 as q
out=Path('reports/s57_codex')
work=Path('runs/s57_codex')
assert not sys.flags.optimize
def start(deep=False):
    assert old.sig(out/'protocol.md')=='dff1bbb0fba4195c439f5019d4074f7ddae6cbe8d93636a372b7be926d4a3687'
    src=setup(deep)
    assert (R/'VERIFIED').exists()
    q.sealed()
    return src
def path(tag,k):return work/(tag+'_'+k+'.npz')
def stamp():
    return old.sig(out/'protocol.md',out/'common57.py',out/'internal57.py',s.R/'frozen.npz',R/'sealed.npz')
def read(tag,k,ix):
    with np.load(path(tag,k)) as z:
        assert str(z['src'])==stamp() and np.array_equal(ix,z['idx'])
        assert str(z['key'])==k and str(z['tag'])==tag
        y=z['y']
        assert y.shape==(2,len(ix),30,3) and np.isfinite(y).all()
        return y,z['stats']
def table(name,rows,cols):
    f=pd.DataFrame(rows,columns=cols.split())
    assert len(f)>0 and f.notna().all().all() and np.isfinite(f.select_dtypes('number')).all().all()
    f.to_csv(out/(name+'.csv'),index=False,float_format='%.15g')
if __name__=='__main__':
    start(True)
    check_partition()
    print('SIGNATURE OK')
