"""Fixed absolute start plus the sealed S54 increment. Only aggregate results leave the machine."""
from prepare import np,R,S,amp,Path
import hashlib, pandas as pd
from score46 import limit
from common46 import weights,by
D=Path('reports/anchor01')
layers=['external','internal','rand42','rand123','rand789']
extra=dict(TCN='tcn_ensemble',Random='rand_ensemble',History='history_tail')
def input0(a):
    h=a['h'].astype(float);c=(a['c']-[5000.,20.,100.])/[1000.,10.,5.]
    r,s=np.triu_indices(3)
    return np.column_stack((c,c[:,r]*c[:,s],h.reshape(len(h),20,16,4).mean(2).reshape(len(h),80),h[:,-16:].reshape(len(h),64)))
def transform(q,train,g,y):
    xt=q[train]; w=weights(g[train])
    u=w@xt; sd=np.sqrt(w@((xt-u)**2)).clip(1e-6)
    mat=(xt-u)/sd
    intercept=w@y
    K=(mat.T*w)@mat+.0053*np.eye(q.shape[1])
    coef=np.linalg.solve(K,mat.T@(w*(y-intercept)))
    return intercept+((q-u)/sd)@coef
def models(a):
    base=input0(a)
    train=a['p']==0
    Y=a['y0'][train]
    reports=[]; preds={}
    sig=hashlib.sha256((D/'encode.py').read_bytes()+(D/'protocol.md').read_bytes()).hexdigest()
    for arm in ['base']+layers:
        if arm!='base':
            b=np.load(R/(arm+'.npz'))
            assert str(b['signature'])==sig and np.array_equal(b['t'],a['t'])
            z=b['z']
            assert np.isfinite(z).all()
            reports.append([arm,float(b['native']),float(b['drift'])])
        preds[arm]=np.column_stack([transform(base if arm=='base' else np.c_[base,z[:,j,:]],train,a['g'],Y[:,j]) for j in range(3)])
    preds['randMean']=np.mean([preds[k] for k in layers[2:]],0)
    for k in extra:preds[k]=preds['base']
    return preds,reports
def res(a,preds,phase):
    name=['sealed','original','other'][phase-1]
    f=np.load(S/(name+'.npz'))
    i=a['p']==phase
    j=slice(None) if phase==1 else f['phase']==2
    assert np.array_equal(a['i'][i],f['i'][j]) and np.array_equal(a['g'][i],f['g'][j])
    dyn=f['parallel_pre'][j]
    diff={m:a['y0'][i]-v[i] for m,v in preds.items()}
    out={m:v+(dyn if m not in extra else f[extra[m]][j]) for m,v in diff.items()}
    for m in out:
        assert np.isfinite(out[m]).all()
        for sign in (1,-1):
            d=sign*amp
            # Constant change throughout valid history and observation, fixed workpoint.
            assert np.max(abs((a['y0'][i]+d-preds[m][i])-diff[m]-d))<1e-8
    return dict(out,S54=dyn),diff
def records(r,cut,anchored):
    L,B=cut
    alarm=(abs(r)/L>B).any(1)
    out=[alarm]
    for w in (float(anchored),1.,481./960):
        out.extend([sum(.5*((~alarm)&((sign*r[:,j]+w*amp[j])/L[j]>B)) for sign in (1,-1)) for j in range(3)])
    return np.column_stack(out)
def write(name,rows,header):
    t=pd.DataFrame(rows,columns=header.split())
    assert len(t)>0 and not t.isna().any().any()
    t.to_csv(D/(name+'.csv'),index=False,float_format='%.13g')
def main():
    assert not (D/'performance.csv').exists()
    a=dict(np.load(R/'starts.npz'));p=a['p']
    preds,audit=models(a)
    print('fit complete',flush=True)
    write('encoder_check',audit,'method native_max_delta mean_max_drift')
    cal,_=res(a,preds,1)
    mask=a['support'][p==1];g=a['g'][p==1][mask]
    cuts={};rows=[]
    for m,r in cal.items():
        L,B=limit(r[mask],g)
        if m=='S54':
            f=np.load(S/'sealed.npz')
            L=f['bounds'][list(f['method']).index('parallel_pre'),:3]
            B=f['bounds'][list(f['method']).index('parallel_pre'),3]
        cuts[m]=(L,B)
        rate=weights(g)@np.any(abs(r[mask])/L>B,1)
        diff=np.sum((abs(r[mask])/L>B)!=(abs(r[mask])>L*B))
        print(m,rate,'calibration rounding cells',int(diff))
        if m!='S54':assert rate<=.0100001
        rows.append([m,*(L*B),rate,int(diff)])
    write('limits',rows,'method N P T matched_cal_bg rounding_cells')
    # No evaluation residuals accessed until fit and calibration have ended.
    perf=[];effects=[];alarm=[];diagnosis=[];coverage=[]
    for phase,tag in [(2,'original'),(3,'other')]:
        results,errors=res(a,preds,phase)
        ix=p==phase;support=a['support'][ix];active=a['active'][ix]
        for sub,pick in [('supported',support),('active',support&active),('incl_extrapolation',np.ones_like(support))]:
            g=a['g'][ix][pick];n=len(np.unique(g))
            meta=[tag,sub,len(g),n]
            coverage.append(meta+[len(g)/(active.sum() if sub=='active' else len(active))])
            seg={};rates={}
            for m,r in results.items():
                v=r[pick];u=by(abs(v),g)
                seg[m]=(u/amp).mean(1)
                perf.append(meta+[m,seg[m].mean(),*u.mean(0)])
                if sub=='incl_extrapolation':continue
                rates[m]=by(records(v,cuts[m],m!='S54'),g)
                alarm.append(meta+[m,*rates[m].mean(0)])
                if m in ['internal','base','external']:
                    d=errors[m][pick];b=results['S54'][pick]
                    # Reconcile the squared residual exactly, without assuming independence.
                    A=by(d*d,g).mean(0);B=by(b*b,g).mean(0);C=2*by(d*b,g).mean(0)
                    F=by(v*v,g).mean(0)
                    assert np.allclose(A+B+C,F)
                    for j,k in enumerate('NPT'):diagnosis.append(meta+[m,k,A[j],B[j],C[j],F[j],by(abs(d),g).mean(0)[j]])
            if sub=='incl_extrapolation':continue
            rng=np.random.default_rng(4601)
            draws=rng.integers(0,n,size=(5000,n))
            for m in results:
                if m in ('internal','S54'):continue
                d=seg['internal']-seg[m]
                l,h=np.quantile(d[draws].mean(1),[.025,.975])
                delta=(1-seg['internal'].mean()/seg[m].mean())*100
                new=rates['internal'].mean(0);old=rates[m].mean(0)
                meet=new[0]<=old[0] and (new[1:]>=old[1:]).all()
                effects.append(meta+[m,delta,d.mean(),l,h,int(len(g)>=100 and n>=10 and delta>=3 and h<0),int(meet)])
    heading='clock scope windows segments '
    write('coverage',coverage,heading+'proportion')
    write('effects',effects,heading+'reference reduction_pct difference low high structural monitoring')
    write('alarms',alarm,heading+'method bg preN preP preT stepN stepP stepT rampN rampP rampT')
    write('decomposition',diagnosis,heading+'method sensor level_mse dynamic_mse cross joint_mse level_mae')
    write('performance',perf,heading+'method scaled N P T')
    print('all gates',np.min(np.array([r[-2:] for r in effects]),axis=0))
if __name__=='__main__':main()
