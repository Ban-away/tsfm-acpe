"""S53 reuses S52 folds, P and R; all new files are in separate directories."""
import common52 as origin
from common52 import (Path,np,pd,fcntl,old,pre,tags,controls,keys,seeds,families,select,
                      changed,inputs,training,dataset,save)
D=Path('reports/s53_codex')
R=Path('runs/s53_codex')
protocol='905513961e8bf199c97d49aa33b8692b7130b30865695e21380abcca8cabb231'
cache='b96f005144dba648e8afa18cdc90dfc450f6a6c012326605bdaa8f5549dcc793'
hybrids=tuple('hybrid'+str(s) for s in seeds)
def lock(label):
    lk=(R/(label+'.lock')).open('a')
    fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lk

def write(name,rows,cols):
    frame=pd.DataFrame(rows,columns=cols.split())
    assert len(frame)>0 and frame.notna().all().all()
    assert np.isfinite(frame.select_dtypes('number')).all().all()
    tmp=D/(name+'.tmp')
    frame.to_csv(tmp,index=False,float_format='%.13g')
    tmp.replace(D/(name+'.csv'))


def ready():
    origin.frozen()
    assert old.sig(D/'protocol.md')==protocol
    assert seeds==(42,123,789) and changed==(pre,'rand42','rand123','rand789')
    assert old.sig(*(origin.out_path(k,t) for k in changed for t in tags),origin.R/'frozen.npz',
                   origin.D/'effects.csv',origin.D/'partition.csv')==cache
    p=pd.read_csv(origin.D/'partition.csv')
    assert len(p)==4 and p.overlap.max()==p.map_overlap.max()==0
    assert p.target_windows.sum()==8719 and p.target_groups.sum()==27
    assert p.filter(regex='error$').max().max()<.001
def code():
    return old.sig(D/'common53.py',D/'probe53.py',D/'protocol.md',origin.D/'probe52.py',
                   origin.D/'common52.py',origin.R/'prepared.npz',Path('reports/s21_codex/encode21.py'),
                   Path('models/chronos-2/config.json'),origin.prior.D/'fit51.py')
def weight_path(key):return R/f'fit_{key}.npz'
def out_path(key,tag):return R/f'{tag}_{key}.npz'
def frozen():
    ready()
    with np.load(R/'frozen.npz') as f:
        assert str(f['code'])==code()
        assert str(f['source'])==old.sig(*(weight_path(m) for m in hybrids))
def fit(key):
    with np.load(weight_path(key)) as f:
        assert str(f['code'])==code() and str(f['model'])==key
        assert f['beta'].shape==(3,30,48) and np.isfinite(f['beta']).all()
        return dict(f)
def output(key,tag,ix):
    with np.load(out_path(key,tag)) as f:
        assert str(f['code'])==code() and str(f['model'])==key and str(f['tag'])==tag
        assert np.array_equal(f['ix'],ix) and str(f['fit'])==old.sig(weight_path(key))
        a=f['outputs']
        assert a.shape==(2,len(ix),30,3) and np.isfinite(a).all()
        return a,f['checks']
