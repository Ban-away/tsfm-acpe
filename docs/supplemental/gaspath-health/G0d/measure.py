"""Read locked pairs only, verify constraints from scratch, summarize at segment level."""
from pairing import *


def read(t):
    bank=np.zeros((len(t),104,19))
    used=np.zeros(len(t),int)
    for z,start in months(t.min(),t.max()):
        i=np.flatnonzero((t>=start)&(t<=z[-1,0]))
        if len(i):
            k=np.searchsorted(z[:,0],t[i])
            bank[i]=z[k[:,None]+np.arange(-103,1)]
            used[i]+=1
    assert (used==1).all() and np.isfinite(bank).all()
    assert np.array_equal(bank[:,:,0],t[:,None]+np.arange(-103,1))
    assert (bank[:,:,2]>=1200).all() and (bank[:,:,5]>=10000).all() and (bank[:,:,10]>=7000).all()
    return bank


def describe(v):
    return [np.median(abs(v)),abs(v).max()]


def analyse(w,g,s,name,strict):
    assert (np.diff(np.sort(w[:,:,-1,0].ravel()))>=160).all()
    x=w.reshape(len(w),2,13,8,19).mean(3)
    temp=x[:,:,:,7:9].mean(3)
    assert np.max(np.ptp(temp,2))<=1+1e-9 and np.ptp(x[:,:,:,9],2).max()<=.5+1e-9
    p=x[:,:,:,2]
    cmd=x[:,:,:,1]
    gap=abs(w[:,:,:8,1]-w[:,:,:8,2]).mean(2)
    dif=lambda a:a[:,0]-a[:,1]
    hours=dif(w[:,:,-1,0])/3600
    dP=dif(p[:,:,-1]);dT=dif(temp[:,:,-1]);dB=dif(x[:,:,-1,9])
    assert abs(dP).max()<=25 and abs(dT).max()<=.5 and abs(dB).max()<=.3 and abs(hours).max()<=24
    j=6 if name=='turn' else 0
    amp=p[:,:,-1]-p[:,:,j]
    speed=np.max(abs(np.diff(p[:,:,j:],axis=2)),2)/8
    rate=speed.max(1)/speed.min(1)
    assert abs(amp).min()>=60 and abs(amp).max()<=600 and (abs(amp).max(1)/abs(amp).min(1)<=1.25).all()
    if name!='direction':
        assert (np.sign(amp)==s[:,None]).all() and abs(dif(p[:,:,j])).max()<=25
    if name=='turn':
        d=p[:,0,6]-p[:,0,0]
        assert (d*s<0).all() and abs(d).min()>=60 and abs(d).max()<=600
        assert ((p[:,0]-p[:,0,6:7])*np.sign(d[:,None])).max()<=25
        assert np.ptp(p[:,1,:7],axis=1).max()<=25
    else:
        u=p*np.sign(amp)[:,:,None]
        assert (np.maximum.accumulate(u,axis=2)-u).max()<=25
        if name=='rate':
            assert (speed[:,0]>=1.5*speed[:,1]).all()
            assert (speed[:,0]*24>=abs(amp[:,0])).all() and (speed[:,1]*24<abs(amp[:,1])).all()
        else:assert (amp[:,0]>0).all() and (amp[:,1]<0).all() and (s==1).all()
    valid=(gap<=100).all(1)
    agree=((cmd[:,:,-1]-cmd[:,:,j])*np.sign(amp)>=60).all(1)
    if name=='turn':agree&=(cmd[:,0,6]-cmd[:,0,0])*np.sign(d)>=60
    same=abs(dif(cmd[:,:,-1]))<=100
    if strict: assert (valid&agree&same).all()
    def output(a):
        z=s*dif(a)
        seg=np.array([z[g==k].mean() for k in np.unique(g)])
        assert len(seg)<12  # frozen support, no inferential intervals
        return dict(segment_mean=seg.mean(),segment_median=np.median(seg),positive=(seg>0).sum(),
                    max_leave_one_shift=abs(seg-seg.mean()).max()/(len(seg)-1) if len(seg)>1 else None)
    v=w[:,:,-8:]
    T=v[:,:,:,7:9].mean(3)
    return dict(pairs=len(w),groups=len(np.unique(g)),pre_gap_both=valid.sum(),
                plus_command_shape=(valid&agree).sum(),all_command=(valid&agree&same).sum(),
                distance=dict(power=describe(dP),temperature=describe(dT),pressure=describe(dB),
                              hours=describe(hours),command=describe(dif(cmd[:,:,-1])),
                              peak_rate_difference=describe(dif(speed)),peak_rate_ratio_median=np.median(rate)),
                delta=dict(exhaust=output(v[:,:,:,-8:].mean((2,3))),
                           speed=output((v[:,:,:,5]/np.sqrt((T+273.15)/288.15)).mean(2)),
                           pressure=output(v[:,:,:,6].mean(2)*1000),
                           fuel_proxy=output(v[:,:,:,3].mean(2)),guide_proxy=output(v[:,:,:,4].mean(2))))


def main():
    assert __debug__ and root.resolve()==Path.cwd()/root and not (root/'paired.json').exists()
    assert checksum(root/'matches.npz')==(root/'sealed').read_text()
    s=json.loads((root/'support.json').read_text())
    with np.load(root/'matches.npz') as ix:
        pairs=dict(ix)
    t=np.unique(np.concatenate([a[:,:2].ravel() for a in pairs.values()]))
    bank=read(t)
    m=pd.read_pickle('runs/sec_v4/minmask.pkl')
    k=np.searchsorted(m.index.to_numpy(dtype='datetime64[m]').astype(int),bank[:,:,0].astype(int)//60)
    assert m.usable.values[k].all()
    groups=m.segment.values[k]
    with np.load(episodes) as f:assert np.isin(groups,f['g'][f['p']==0]).all()
    results={}
    for tag,a in pairs.items():
        name,label=tag.split('_')
        report=s['counts'][name][label]
        assert len(a)==report['pairs'] and len(np.unique(a[:,2]))==report['groups']
        if not len(a):
            results[tag]=dict(pairs=0,groups=0)
            continue
        assert np.unique(a[:,:2]).size==2*len(a)
        idx=np.searchsorted(t,a[:,:2])
        assert (groups[idx]==a[:,2,None,None]).all()
        results[tag]=analyse(bank[idx],a[:,2],a[:,3],name,label=='command')
    save('paired',results)


if __name__=='__main__': main()
