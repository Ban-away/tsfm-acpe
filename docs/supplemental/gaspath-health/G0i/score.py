"""Equal-order absolute-error credit with matched segment resampling."""
from project import D,Path,T,FAMS,SEEDS,CH,keys,SCALE,cuts,s,old,np,os,json,fcntl,check,audit


def stats(tag,ix,src):
    take=lambda key:src[tag+'_'+key]
    g,e=take('g'),take('e')
    group,inv,n=np.unique(g,return_inverse=True,return_counts=True)
    weights=1./(n[inv]*len(group)*30)
    def pool(a):
        y=np.stack([a[g==k].mean((0,1)) for k in group])
        check('direct',y.mean(0),np.einsum('n,ntk->k',weights,a))
        return np.c_[y,(y/SCALE).mean(1)]
    base=pool(abs(e))
    draw=np.random.default_rng(4601).integers(len(group),size=(5000,len(group)))
    W=np.stack([np.bincount(d,minlength=len(group))/len(group) for d in draw])
    def ci(x):
        z=np.quantile(x[draw].mean(1),[.025,.975])
        check('interval',z,np.percentile(W@x,[2.5,97.5]))
        return [x.mean(),*z]
    def measure(pair):
        P,N=pair
        V0=np.abs(e)
        VN=V0-abs(e-N)
        VP=V0-abs(e-P)
        V=V0-abs(e-P-N)
        cp=pool(.5*(VP+V-VN))
        cn=pool(.5*(VN+V-VP))
        loss=pool(abs(e-P-N))
        check('credit',cp+cn,base-loss)
        return dict(mae=loss,P=cp,N=cn,Nfirst=pool(VN),Nlast=pool(V-VP),
                    absP=pool(abs(P)),absN=pool(abs(N)),absD=pool(abs(P+N)))
    raw={m:take(m)[:,ix] for m in keys}
    data={m:measure(x) for m,x in raw.items()}
    for f in FAMS:
        terms=[f+str(k) for k in SEEDS]
        data[f+'_ensemble']=measure(sum(raw[n]/3 for n in terms))
        data[f+'_mean']={k:np.mean([data[n][k] for n in terms],0) for k in data[T]}
    for tbl in ('effects','path'):
        rows=old.csv(s.D,tbl)
        rows=rows[(rows.clock==tag)&(rows.condition=='active480')]
        for name in ['tail']+[m for m in data if m!=T]:
            for j in ([3] if tbl=='effects' else range(3)):
                r=rows[rows.control==name]
                if j<3:r=r[r.channel==CH[j]]
                assert len(r)==1 and r.iloc[0].windows==len(g) and r.iloc[0].groups==len(group)
                v=data[T]['mae'][:,j]
                b=(base if name=='tail' else data[name]['mae'])[:,j]
                check('reference',[v.mean(),b.mean(),1-v.mean()/b.mean(),*ci(v-b),int(sum(v<b))],
                      r.iloc[0][['pretrained','baseline','reduction','delta','lo','hi','lower']].to_numpy(float))
    out=dict(windows=len(g),groups=len(group),models={},contrasts={},verdict={})
    out['models']['tail']={ch:dict(mae=ci(base[:,j])) for j,ch in enumerate(CH)}
    dif={}
    for m,row in data.items():
        out['models'][m]={ch:{key:ci(val[:,j]) for key,val in row.items()} for j,ch in enumerate(CH)}
        if m==T:continue
        G=row['mae']-data[T]['mae']
        P=data[T]['P']-row['P']
        N=data[T]['N']-row['N']
        first=data[T]['Nfirst']-row['Nfirst']
        last=data[T]['Nlast']-row['Nlast']
        check('balance',P+N,G)
        check('order',.5*(first+last),N)
        dif[m]=dict(G=G,P=P,N=N)
        c=out['contrasts'][m]={}
        for j,ch in enumerate(CH):
            r=c[ch]={k:ci(v[:,j]) for k,v in dict(G=G,P=P,N=N,H=N-G/2,Nfirst=first,Nlast=last).items()}
            r['reduction']=G[:,j].mean()/row['mae'][:,j].mean()
            r['improved']=int(sum(G[:,j]>0))
            r['n_positive']=int(sum(N[:,j]>0))
            r['sd']=G[:,j].std(ddof=1)
            z=G[:,j]-G[:,j].mean()
            a=z@P[:,j]/(z@z)
            b=z@N[:,j]/(z@z)
            check('variance',a+b,1.)
            r.update(varP=a,varN=b)
            for name,arr in dif[m].items():
                u=arr[:,j]
                leave=(u.sum()-u)/(len(u)-1)
                r['loo'+name]=[leave.min(),leave.max()]
            if ch=='joint':
                cv={k:((z@v[:,:3])/SCALE/3/(z@z)).tolist() for k,v in dif[m].items()}
                check('scaled_variance',sum(cv['G']),1.)
                r['cov_fractions']=cv
    for fam in FAMS:
        pairs=out['contrasts']
        net=all(pairs[fam+str(k)]['joint']['G'][0]>0 for k in SEEDS)
        new=all(pairs[fam+str(k)]['joint']['H'][0]>0 for k in SEEDS)
        for kind in ('_ensemble','_mean'):
            a=pairs[fam+kind]['joint']
            net=net and a['G'][1]>0 and a['reduction']>=.03
            new=new and a['H'][1]>0
        out['verdict'][fam]=dict(net=bool(net),major=bool(net and new and out['models'][T]['joint']['N'][1]>0))
    print(tag,ix,out['verdict'],flush=True)
    return out,(group,dif)


def shift(a,b):
    common,ia,ib=np.intersect1d(a[0],b[0],return_indices=True)
    out={'shared_segments':len(common),'contrasts':{}}
    n=len(common)
    draw=np.random.default_rng(4601).integers(n,size=(5000,n))
    for m,d in a[1].items():
        change=out['contrasts'][m]={}
        for j,ch in enumerate(CH):
            row=change[ch]={}
            for key,x in d.items():
                y=b[1][m][key]
                u=x[ia,j];v=y[ib,j]
                w=v-u
                total=y[:,j].mean()-x[:,j].mean()
                diff=w.mean()
                row[key]=dict(total=total,matched=diff,composition=total-diff,
                    matched_ci=np.percentile(w[draw].mean(1),[2.5,97.5]).tolist(),
                    positive_both=int(((u>0)&(v>0)).sum()),opposite=int((u*v<0).sum()),
                    correlation=float(np.corrcoef(u,v)[0,1]))
            for key in ('total','matched','composition'):
                check('clock_balance',row['P'][key]+row['N'][key],row['G'][key])
    return out


def main():
    guard=(D/'score.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert __debug__ and not (D/'report.json').exists()
    with np.load(D/'partition.npz') as src:
        assert str(src['stamp'])==s.old.sig('reports/g0i/project.py','reports/g0i/protocol.md',s.R/'frozen.npz')
        result=dict(projection=json.loads(str(src['projection'])),checks=json.loads(str(src['checks'])))
        for i,cut in enumerate(cuts):
            table=result[str(cut)]={}
            table['original'],a=stats('original',i,src)
            table['other'],b=stats('other',i,src)
            table['clock_change']=shift(a,b)
            table['major']=all(table[tag]['verdict'][f]['major'] for tag in s.tags for f in FAMS)
    assert audit['reference_n']==2*88
    result['checks'].update(audit)
    result['stable']=result[str(cuts[0])]['major']==result[str(cuts[1])]['major']
    file=Path(os.environ['GASPATH_SCRATCH'])/'report.json'
    file.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    os.link(file,D/file.name)
    print('verified',dict(audit),flush=True)


if __name__=='__main__':main()
