"""Second path to the window-level results using only S55 means, not S58 block predictions."""
from score58 import *
def events(v,cut):
    b=cut[4:7]
    flag=np.max(abs(v)/b,axis=1)>1
    cols=[flag]
    for amp0 in (amp,amp*481/960):
        for j in range(3):
            new=np.zeros(len(v))
            for sign in (-1,1):
                shifted=v[:,j]+sign*amp0[j]
                new+=.5*((sign*shifted>b[j])&~flag)
            cols.append(new)
    return np.column_stack(cols)
def main():
    assert (work/'VERIFIED').exists()
    src=start()
    C=sealed();orig=q.sealed()
    b=coeff()
    rows=[];diff=[]
    df=csv(out,'metrics').set_index(['clock','subset','model'])
    for tag in tags:
        with np.load(R/(tag+'.npz')) as f:
            assert str(f['src'])==q.sig()
            i,g,p,active,z=[f[k] for k in ('i','g','phase','active',base)]
        for m in (pre,'rand42','rand123','rand789','tcn42','tcn123','tcn789','gru42','gru123','gru789'):
            v=s.fixed_net(tag,i,m).astype(float)
            k='add_'+m
            bet=b[k];ref=None
            for transform in ([False,True] if m in changed else [False]):
                if transform:v[0]=read(tag,m,i)[0]
                mn=v.sum(2)/30
                change=(v[:,:,:6].sum(2)/6-mn)*1.25
                offset=bet[:,0][None,:].copy()
                for j in range(2):
                    offset=offset+mn[j]*bet[:,1+j]+change[j]*bet[:,3+j]
                name=('sep_' if transform else 'add_')+m
                residual=z-offset
                hit=events(residual,C[name])
                fix=events(residual,orig[pre])
                for sub,sel in [('all',p==2),('active',(p==2)&active)]:
                    a=np.c_[abs(residual),hit]
                    last=df.loc[(tag,sub,name),['absN','absP','absT',*measures]].to_numpy(float)
                    err=abs(old.weights(g[sel])@a[sel]-last).max()
                    assert err<1e-8,(tag,sub,name,err)
                    rows.append([tag,sub,name,err])
                    if m==pre and transform:
                        # Both new models use the same T54 limit. Do not select thresholds.
                        basehit=events(z-ref,orig[pre])
                        d=fix[sel]-basehit[sel]
                        by=old.by(d,g[sel])
                        ci=np.quantile(q.boot(len(by))@by,[.025,.975],axis=0)
                        for j,label in enumerate(measures):
                            diff.append([tag,sub,label,int(np.count_nonzero(d[:,j])),by[:,j].mean(),*ci[:,j]])
                if not transform:ref=offset
    table('audit',rows,'clock subset model max_error')
    table('fixed',diff,'clock subset metric changed delta lo hi')
    print('SAFE',len(rows),max(r[-1] for r in rows))
if __name__=='__main__':main()
