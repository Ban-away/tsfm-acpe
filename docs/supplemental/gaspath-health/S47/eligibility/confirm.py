"""Check previous use at the operating-segment level. No model scoring or database access."""
from pathlib import Path
import csv
import fcntl
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = Path('runs')
REP = Path('reports')


def table(stage, name):
    root = REP / ('s%d_codex' % stage) if stage else HERE
    return pd.read_csv(root / (name+'.csv'))


def one(df, **keys):
    for k, v in keys.items():
        df = df[df[k] == v]
    assert len(df) == 1, keys
    return df.iloc[0]


def cache(stage, name, fields):
    with np.load(RUN / ('s%d_codex' % stage) / (name+'.npz')) as z:
        return [z[k] for k in fields.split()]


def prior_usage(m):
    # Only rows whose earlier role can be checked against an actual output.
    times = m.index.to_numpy(dtype='datetime64[m]').astype(int)
    def groups(st, nm):
        t, g, f = cache(st, nm, 't g f')
        i = np.searchsorted(times, t//60)
        assert np.array_equal(times[i], t//60)
        assert np.array_equal(m.segment.values[i], g) and m.usable.values[i].all()
        assert np.array_equal(f, np.searchsorted(np.array(['2023','2024'], dtype='datetime64[s]').astype(int),t,side='right'))
        return t, g, f
    power_t, power_g, pf = groups(23,'actual')
    for branch in range(2):
        for block in range(1,7):
            t,v = cache(23,'actual%d_%d' % (branch,block),'t v')
            assert np.array_equal(t,power_t[branch::2]) and np.isfinite(v).all()
    # actual23.py uses all fitted rows in the 'all' setting, then scores all calibration rows.
    a = one(table(23,'actual'),fit='all', cohort='cal',seconds=96,model='triple')
    assert (a.train,a.train_groups) == ((pf==0).sum(),len(set(power_g[pf==0])))
    assert (a.events,a.groups) == ((pf==1).sum(),len(set(power_g[pf==1])))

    # hold_safe23.py restricted fitting to steady rows but evaluated the entire calibration cohort.
    ht,hg,hf = groups(23,'holds')
    pred, = cache(23,'safe','hold_ridge')
    assert pred.shape == (len(ht),6) and np.isfinite(pred[hf==1]).all()
    h = one(table(23,'natural_safe'),fold=1,stratum='all',model='ridge',seconds=96)
    assert (h.windows,h.segments) == ((hf==1).sum(),len(set(hg[hf==1])))

    # paired29.py selected the complete supported fitting set. Check both records in each pair.
    pt,pg,pk = groups(29,'pair_index')
    u = one(table(29,'support'),cohort='fit')
    assert (u.supported,u.supported_groups) == ((pk==0).sum(),len(set(pg[pk==0])))
    t,i,j,new = cache(29,'pair_jobs','t i j new')
    assert np.array_equal(t,(pt[:,None]+np.array([-320,0])+64).ravel())
    pre_t, = cache(29,'base0','t')
    assert np.array_equal(t[i],pre_t[j])
    ix = [i]
    for branch in range(2):
        ids,v = cache(29,'pairs%d' % branch,'ids values')
        assert np.array_equal(ids,new[branch::2]) and np.isfinite(v).all()
        ix.append(ids)
    assert np.array_equal(np.sort(np.concatenate(ix)),np.arange(len(t)))
    res = one(table(29,'pairlevel'),method='history_c2')
    assert (res.points,res.groups) == ((pk==2).sum(),len(set(pg[pk==2])))
    return [('s23_power_fit',power_g[pf==0]),('s23_power_calibration',power_g[pf==1]),
            ('s23_hold_evaluation',hg[hf==1]),('s29_pair_fit',pg[pk==0])]


def clock_check(m):
    # Enumerate wall-clock right endpoints on the minute axis, then take the complement of S47.
    prev = set()
    for name,clock in [('episodes','original'),('offset','other')]:
        g,p = cache(46,name,'g p')
        for phase,label in [(2,'late'),(3,'short')]:
            ref = one(table(47,'metrics'),phase=label,method='parallel_pre',sample=clock,subset='all')
            assert (ref.windows,ref.groups) == ((p==phase).sum(),len(set(g[p==phase])))
        if clock=='original':
            for ph,label in enumerate(['fit','cal']):
                row=one(table(46,'clock'),phase=label)
                assert (row.windows,row.groups)==((p==ph).sum(),len(set(g[p==ph])))
        prev.update(g)
    tt = m.index.to_numpy(dtype='datetime64[m]').astype(int)
    seg = m.segment.to_numpy()
    idx = np.flatnonzero(((tt+1)%15==0)&m.usable.values)
    idx=idx[idx>=13]
    # Explicitly require every one of the 14 minute marks, including the first partial minute.
    a = idx[:,None]-np.arange(14)
    take = (np.all(m.usable.values[a],axis=1)&np.all(seg[a]==seg[idx,None],axis=1)
            &np.all(np.diff(tt[a],axis=1)==-1,axis=1))
    idx = idx[take]
    ref = one(table(0,'archive'))
    assert len(idx)==ref.time_candidates
    end = 60*(tt[idx]+1)
    lab = seg[idx]
    paths = sorted((RUN/'s23_codex/monthly').glob('??????.npy'))
    starts=[]; stops=[]
    for p in paths:
        x=np.load(p,mmap_mode='r')
        starts.append(int(x[0,0]))
        stops.append(int(x[-1,0]))
    left=np.searchsorted(starts,end-1,side='right')-1
    covered=(left>=0)&(np.asarray(stops)[left]>=end-1)
    assert sum(~covered)==ref.missing_end_month
    # A missing terminal second can never form an 800-second record.
    outside=~np.isin(lab,list(prev))
    use=covered&outside
    ok=np.zeros(len(end),dtype=bool)
    for k in np.unique(left[use]):
        x=np.load(paths[k],mmap_mode='r')
        j=np.flatnonzero((left==k)&use)
        # Walk back from the final second, independently of the forward search in audit.py.
        last=np.searchsorted(x[:,0],end[j]-1)
        for b in range(0,len(j),80):
            ii=j[b:b+80]
            vi=last[b:b+80,None]-np.arange(800)
            block=x[np.maximum(vi,0)]
            if (vi<0).any() and k>0:
                prior=np.load(paths[k-1],mmap_mode='r')
                assert len(prior)>=-vi.min()
                block[vi<0]=prior[vi[vi<0]]
            valid=((block[:,:,0]==end[ii,None]-1-np.arange(800))&np.isfinite(block).all(2)
                   &(block[:,:,2]>=1200)&(block[:,:,5]>=10000)&(block[:,:,10]>=7000))
            ok[ii]=valid.all(1)
    assert not set(lab[ok])&prev
    ref=one(table(0,'windows'),period='all')
    for phase,col in [(0,'outside_primary'),(900,'outside_shifted')]:
        assert int(sum(ok&(end%1800==phase))) == int(ref[col])
    assert len(prev)+len(set(lab[ok]))==one(table(0,'cohorts'),period='all').either
    return lab[ok],end[ok]%1800

def main():
    with (HERE/'eligibility.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        minute=pd.read_pickle(RUN/'sec_v4/minmask.pkl')
        used = prior_usage(minute)
        lab,phase=clock_check(minute)
        rows=[]
        remaining=set(lab)
        for name,g in used:
            ids=remaining&set(g)
            remaining-=ids
            a=np.isin(lab,list(ids))
            rows.append((name,len(g),len(set(g)),len(ids),int((a&(phase==0)).sum()),
                         int((a&(phase==900)).sum()),int(np.isin(g,list(ids)).sum()),len(remaining)))
        assert sum(t[3] for t in rows)+len(remaining)==len(set(lab))
        print('outside S47',len(set(lab)),len(lab),'prior use verified',len(set(lab))-len(remaining))
        print('unresolved',len(remaining))
        target=HERE/'provenance.csv'
        tmp=target.with_suffix('.partial')
        with tmp.open('w',encoding='utf8',newline='') as out:
            w=csv.writer(out,lineterminator='\n')
            w.writerow('prior_role prior_examples prior_segments assigned_segments primary_windows shifted_windows prior_examples_in_assigned remaining'.split())
            w.writerows(rows)
        tmp.replace(target)

if __name__=='__main__':
    main()
