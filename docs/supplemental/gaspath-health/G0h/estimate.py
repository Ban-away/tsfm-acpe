"""Nested G0h regressions. Split validation according to the pre-existing four segment folds."""
from encode import D,R,np,s,guard,stamp,save,verify,sys
from fit46 import blockcols,solve
from scipy.linalg import lstsq


def orthogonal(H,X,t,tr,w):
    n=len(t)
    U=np.empty((n,30))
    log=[]
    for j in range(30):
        A=np.c_[H,X[:,j]]
        m=w@A[tr]
        scale=np.sqrt(w@(A[tr]-m)**2).clip(1.e-8)
        A=np.c_[np.ones(n),(A-m)/scale]
        b,_,rank,_=lstsq(A[tr]*np.sqrt(w[:,None]),t[tr,j]*np.sqrt(w),cond=1e-10,lapack_driver='gelsd')
        z=t[:,j]-A@b
        sig=lambda v:np.sqrt(w@(v[tr]-w@v[tr])**2)
        raw=sig(t[:,j])
        sd=sig(z)
        defect=abs(A[tr].T@(w*z[tr])).max()/max(raw,1.e-10)
        assert defect<1.e-6,defect
        drop=sd<1.e-10 or sd<raw*1.e-8
        log.append([sd/max(raw,1.e-10),rank,defect,int(drop)])
        U[:,j]=0 if drop else z
    return U,np.array(log)


def cpu(H,X,y,tr,g,limit):
    from scipy.linalg import solve as lin
    j=5
    V=np.c_[H,X[:,j]]
    w=s.old.weights(g[tr])
    m=w@V[tr]
    scale=np.sqrt(w@(V[tr]-m)**2).clip(1.e-6)
    full=np.c_[np.ones(len(g)),(V-m)/scale]
    A=full[tr]
    target=y[tr,j]
    reg=np.eye(A.shape[1])*.0053
    reg[0,0]=0
    weight=w
    for _ in range(10):
        L=A.T*weight
        b=lin(L@A+reg,L@target,assume_a='pos')
        weight=w*np.minimum(1,limit/np.maximum(abs(A@b-target),1.e-7))
    return full[~tr]@b


def source(pos):
    return s.old.sig(D/'protocol.md',D/'estimate.py',D/'prepare.py',D/'encode.py',
       s.old.OD/'fit46.py',R/f'net{pos}.npz',*(s.foldpath(k,s.changed[pos]) for k in range(4)))


def run(pos,a):
    g=a['g']
    m=s.changed[pos]
    source_id=source(pos)
    dst=R/f'pred{pos}.npz'
    if dst.exists():
        with np.load(dst) as d:assert str(d['source'])==source_id
        print('existing result',pos);return
    verify(pos,a,stamp())
    pro=s.old.sig(D/'protocol.md',D/'prepare.py',s.R/'design.npz')
    pred=np.zeros((len(g),30,5))
    support=np.empty((len(g),30),bool)
    seen=np.zeros(len(g))
    audit=[];ratios=[];maxgap=0.
    with np.load(R/f'net{pos}.npz') as net:
        for k in range(4):
            tr=a['fold']!=k;te=~tr
            assert np.array_equal(net[f'ix{k}'],np.flatnonzero(tr))
            idx,h,cc=s.read_fold(k,m,a)
            assert np.array_equal(idx,np.flatnonzero(te)) and max(cc[8:])<.003
            q=np.empty((2,len(g),30,3))
            q[:,te]=h[0];q[:,tr]=net[f'out{k}']
            with np.load(R/f'input{k}.npz') as f:
                assert str(f['src'])==pro
                u=dict(f)
            assert u['gap']<.001
            maxgap=max(maxgap,u['gap'].item())
            assert np.array_equal(u['tail'][te],a['h'][te,-16:])
            assert np.allclose(u['y'][te],a['y'][te],rtol=0,atol=1.e-6)
            support[te]=u['eligible']
            seen[te]+=1
            w=s.old.weights(g[tr])
            for j,lim in enumerate((3.,1.,.15)):
                A,B=blockcols(u['A'],None,u['Z'],u['V'],j,None,'common')
                H=np.c_[A,u['tail'][:,:,j]]
                X=np.concatenate((B,q[:,:,:,j].transpose(1,2,0)),2)
                assert X.shape[2]+H.shape[1]==63
                y=u['y'][:,:,j]
                # Never provide validation targets to a numerical solver.
                lab=np.where(tr[:,None],y,0.)
                def predict(Z,slot):
                    val,beta=solve(H,Z,lab,g,tr,lim)
                    assert np.isfinite(val).all() and np.isfinite(beta).all()
                    pred[te,:,slot]=val[te]
                    error=abs(cpu(H,Z,lab,tr,g,lim)-val[te,5]).max()
                    assert error<1e-7,error
                    audit.append(error)
                predict(X,j)
                if j==2:
                    raw=u['v'][:,:,0]
                    ctrl=np.concatenate((X,u['v'],u['short'][:,None,:]*raw[:,:,None]),2)
                    Z,details=orthogonal(H,ctrl,raw*q[0,:,:,2],tr,w)
                    ratios.append(details)
                    predict(ctrl,3)
                    predict(np.concatenate((ctrl,Z[:,:,None]),2),4)
            print(m,'fold',k,te.sum(),'CPU replay',max(audit),flush=True)
    assert np.all(seen==1)
    save('pred'+str(pos),prediction=pred,coverage=support,stat=np.stack(ratios),cpu=max(audit),
         gap=maxgap,model=m,source=source_id,g=g,fold=a['fold'])
    print('prediction sealed',m,flush=True)


if __name__=='__main__':
    card=int(sys.argv[1])
    assert card in (0,1)
    lock=guard('estimate'+str(card))
    a=s.fit_data()
    for pos in (card,card+2):run(pos,a)
