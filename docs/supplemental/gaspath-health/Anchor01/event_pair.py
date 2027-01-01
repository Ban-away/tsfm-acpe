"""Anonymous reproduction. x columns: second within day, criterion proxy input (min),
front, last, total, power, intake temperature, pressure, valve feedback, outlet pressure,
rotor speed, exhaust mean. Supply authorized data and the original site-specific threshold.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
def pairs(x,threshold):
    t=x[:,0].astype('int64')
    assert np.all(np.diff(t)>0) and t.min()>=0 and t.max()<86400
    a=(x[:,1]>threshold)&(x[:,5]>=1200)
    near=a[1:]&a[:-1]&(np.diff(t)==1)
    ok=np.r_[near,False]|np.r_[False,near]
    minutes=[];hits=[];times=[]
    for m in np.unique(t//60):
        ix=t//60==m
        if ix.sum()==60 and (x[ix,5]>=1200).all() and np.isfinite(x[ix]).all():
            minutes.append(x[ix].mean(0));hits.append(ok[ix].sum());times.append(m)
    v=np.array(minutes);hm=np.array(times);hit=np.array(hits)
    q=np.flatnonzero(hit>=30);c=np.flatnonzero((hm<180)&(hit==0))
    assert not set(q)&set(c)
    z=v[:,5:8]/[25,.5,.3]
    cost=z[q,None]-z[c]
    d=np.where((abs(cost)<=1).all(2),(cost**2).sum(2),1e6)
    i,j=linear_sum_assignment(d)
    keep=d[i,j]<1e6
    b=q[i[keep]];s=c[j[keep]]
    return v[b],v[s],len(q),len(c)
