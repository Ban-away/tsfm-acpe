"""Post-stop accounting of reasons in the matched-stroke, separated-speed candidate pool.
No pressure, modification of thresholds, replacement matches or prediction tests.
"""
import numpy as np,json,csv
from scan import R,D
A=np.load(R/'sealed.npz')
assert not A['passed']
out=[]
for label in ['primary','all_starts']:
    observed=[]
    for i in range(27):
        v=np.load(R/f'segment{i}.npz')
        t=A[label+'_nodes_'+str(i)]
        B=v['b'][np.searchsorted(v['t'],t)]
        U=B[:,-1]-B[:,0]
        limit=np.maximum(15.,3*np.sqrt(2)*A['scales'][int(v['fold'])])
        j,k=np.triu_indices(len(t),1)
        keep=(t[k]-t[j]>=160)&(t[k]-t[j]<=86400)&(U[k,0]*U[j,0]>0)&(U[k,3]*U[j,3]>0)
        j,k=j[keep],k[keep];dd=U[k]-U[j]
        selected=(dd[:,2]*dd[:,3]>0)&(abs(dd[:,2:4])>=limit-1.e-8).all(1)&(abs(dd[:,1])<=.05000001)
        for x,y in zip(j[selected],k[selected]):
            db=abs(B[x]-B[y]);m=abs(U[x,0]/U[y,0])
            p=(db[0,0]<=25.00000001,db[-1,0]<=25.00000001,max(m,1/m)<=1.250000001)
            env=bool(db[[0,4],4].max()<=.500000001 and db[[0,4],5].max()<=.300000001)
            mech=bool(db[:,6].max()<=20.00000001 and max(db[0,2:4])<=20.00000001 and db[:,1].max()<=.200000001)
            observed.append([*p,env,mech])
    dx=np.asarray(observed,bool)
    a,b,c,e,m=dx.T
    n=lambda v:int(v.sum())
    assert not (a&b&c).any()
    out.append(dict(pool=label,before_load=len(dx),start=n(a),end=n(b),ratio=n(c),
          start_end=n(a&b),start_ratio=n(a&c),end_ratio=n(b&c),all_load=n(a&b&c),
          all_non_load=n(e&m),all_conditions=n(a&b&c&e&m)))
with (D/'exclusion.csv').open('w',newline='') as file:
    writer=csv.DictWriter(file,fieldnames=list(out[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(out)
print(out)
