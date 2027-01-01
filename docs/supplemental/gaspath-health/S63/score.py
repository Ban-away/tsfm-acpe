"""Reuse S54's complete readout and the sealed strong baselines. No coefficient fitting."""
from forward import R,D,s,proof
from functools import lru_cache
import numpy as np,pandas as pd,score48,linear,finalize
score48.weights_for=lru_cache(None)(score48.weights_for)
rows=[];checks=[];did=[];audit=[];data={}
def metrics(res,mask,g,stop):
    z=s.old.by(np.abs(res[mask,:stop]).mean(axis=1),g[mask])
    return np.c_[z,(z/s.old.amp).mean(1)]
def clock(tag):
    d=s.old.sample(tag);ix=s.select(d,tag)
    a=s.eval_data(d,ix);g=a['g'];y=a['y']
    long=d['p'][ix]==2;active=long&d['active'][ix]
    assert np.array_equal(a['h'],d['x'][ix,:320,1:]-d['driver'][ix,:320])
    assert not set(g)&set(d['g'][d['p']<2])
    cases=[('first96',long,6),('active480',active,30)]
    tab={c:{} for c,_,_ in cases}
    def measure(label,v,scope=None):
        assert np.isfinite(v).all()
        for c,m,b in cases:
            if scope is None or c==scope:tab[c][label]=metrics(v,m,g,b)
    def family(prefix,arrays,scope=None):
        for k,r in zip(s.seeds,arrays):measure(prefix+str(k),r,scope)
        measure(prefix+'_ensemble',sum(r/3 for r in arrays),scope)
        for c in tab:
            if scope is None or c==scope:
                tab[c][prefix+'_mean']=np.mean([tab[c][prefix+str(k)] for k in s.seeds],axis=0)
    def native(k):
        v=s.fixed_net(tag,ix,k)
        return y-s.apply(a,v,k,s.readfit(k)['beta'])
    base=np.load(s.old.R/('base_'+tag+'.npz'))
    assert abs(base['driver'][ix]-y).max()<1e-8
    for k in s.linear+s.extra:
        if k in s.extra:res=y-s.apply(a,None,k,s.readfit(k)['beta'])
        elif k in base.files:res=base[k][ix]
        else:
            with np.load(s.old.R/('head_'+k+'.npz')) as f:res=y-f[tag][ix]
        measure(k,res)
    for fam in s.families:family(fam,[native(fam+str(v)) for v in s.seeds])
    base.close()
    rL=y-linear.infer(a,None,linear.fetch(linear.models()['L'])['q'])
    measure('full_history',rL)
    tuned=[]
    for k in s.seeds:
        with np.load(finalize.R/f'{tag}_{k}.npz') as f:
            assert str(f['signature'])==finalize.signature() and np.array_equal(f['ix'],ix)
            tuned.append(y-s.apply(a,f['out'],f'tcn{k}',finalize.get(k)['beta'].numpy()))
    family('tuned',tuned)
    rand={'I':[],'O':[]}
    for idx,key in enumerate(s.changed):
        scope=active if idx else long
        net=s.fixed_net(tag,ix,key)
        beta=s.readfit(key)['beta']
        rr=y-s.apply(a,net,key,beta)
        if not idx:measure('A',rr)
        with np.load(R/f'{tag}_{key}.npz') as z:
            assert str(z['source'])==proof() and np.array_equal(z['take'],np.flatnonzero(scope))
            uv=z['y'];replay=z['replay'].item()
            assert replay<.003
            err=0.
            for label,v in zip(['O','I'],uv):
                alt=net.copy();alt[0,scope]=v
                res=y-s.apply(a,alt,key,beta)
                # Only the column corresponding to the first branch may change.
                chk=rr[scope]-(v.astype(float)-net[0,scope].astype(float))*beta[:,:,-2].T
                err=max(err,abs(chk-res[scope]).max())
                assert err<1e-7
                if idx:rand[label].append(res)
                else:measure(label,res)
            checks.append([tag,key,scope.sum(),replay,err,float(z['rms'].min()),float(z['rms'].max())])
    for label,rs in rand.items():family('rand'+label,rs,'active480')
    ref=pd.read_csv(s.D/'effects.csv').set_index(['clock','condition','control']).sort_index()
    ab=pd.read_csv(linear.D/'effects.csv')
    tc=pd.read_csv(finalize.D/'effects.csv')
    for c,m,b in cases:
        t=tab[c];p=t['A'];meta=[tag,c,int(m.sum()),len(p)]
        for label,x in t.items():data[tag+'_'+c+'_'+label]=x
        err=[]
        for k in ref.loc[tag,c].index:
            val=ref.loc[tag,c,k];q=score48.pair(p[:,3],t[k][:,3])
            err.append(abs(np.array(q)-val[['pretrained','baseline','reduction','delta','lo','hi','lower']].values).max())
        row=ab[(ab.clock==tag)&(ab.condition==c)&(ab.channel=='joint')&(ab.left=='T')&(ab.right=='L')].iloc[0]
        err.append(abs(t['full_history'][:,3].mean()-row.baseline))
        for suffix in ('42','123','789','_mean','_ensemble'):
            row=tc[(tc.clock==tag)&(tc.condition==c)&(tc.channel=='joint')&(tc.control=='tcn'+suffix)&(tc.comparison=='pre_vs_tuned')].iloc[0]
            err.append(abs(t['tuned'+suffix][:,3].mean()-row.right))
        assert max(err)<1e-8,max(err)
        audit.append([*meta,len(err),max(err)])
        for l,r in [('I',k) for k in t if k!='I']+[('O','A')]:
            for j,ch in enumerate(s.channels):
                pair=score48.pair(t[l][:,j],t[r][:,j])
                rows.append([*meta,l,r,ch,*pair])
        if c=='active480':
            for suff in ('42','123','789','_mean','_ensemble'):
                for j,ch in enumerate(s.channels):
                    pre=t['I'][:,j]-t['O'][:,j]
                    rd=t['randI'+suff][:,j]-t['randO'+suff][:,j]
                    did.append([*meta,suff,ch,pre.mean(),rd.mean(),*score48.delta_ci(pre,rd)])
if __name__=='__main__':
    s.frozen(True)
    q=np.load('runs/anchor01/starts.npz')
    ids=[set(q['g'][q['p']==k]) for k in range(4)]
    assert list(map(len,ids))==[27,17,30,30] and ids[2]==ids[3]
    assert not ids[0]&ids[1] and not ids[2]&(ids[0]|ids[1])
    assert np.diff(np.sort(q['t'])).min()>=900
    for tag in s.tags:clock(tag)
    for filename,frame,cols in [
        ('audit',audit,'clock condition windows groups comparisons max_error'),
        ('implementation',checks,'clock weight windows replay_error readout_error min_disagreement max_disagreement'),
        ('interaction',did,'clock condition windows groups seed channel pretrained random delta lo hi lower'),
        ('effects',rows,'clock condition windows groups arm control channel candidate baseline reduction delta lo hi lower')]:
        z=pd.DataFrame(frame,columns=cols.split())
        assert not z.isna().any().any() and np.isfinite(z.select_dtypes('number')).all().all()
        z.to_csv(D/(filename+'.csv'),index=False)
    np.savez(R/'paired.npz',**data)
    print('SCORED')
