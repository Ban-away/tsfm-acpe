"""Audit near-zero random-model effects before/after the frozen readout, no new forward passes."""
from route61 import *
import csv
def main():
    rows=[]
    for tag in s.tags:
        d=s.old.sample(tag);ix=s.select(d,tag)
        g=d['g'][ix];long=d['p'][ix]==2
        for key in keys:
            z,_=get(tag,key,ix)
            net=s.fixed_net(tag,ix,key)
            q=s.readfit(key)['beta'][:,:,-2:].transpose(2,1,0)[:,None,:,:]
            for i,k in enumerate('PER'):
                change=z[i].astype(float)-net
                dx=(change*q).sum(0)
                for c,m,l in [('first96',long,6),('active480',long&d['active'][ix],30)]:
                    def impact(x):
                        return float((s.old.by(abs(x[m,:l]).mean(1),g[m])/s.old.amp).mean())
                    rows.append([tag,key,c,k,impact(change[0]),impact(change[1]),impact(dx)])
    assert len(rows)==48 and np.isfinite(np.array(rows)[:,4:].astype(float)).all()
    with (D/'readout.csv').open('x',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('clock model condition mode fine coarse combined'.split())
        w.writerows(rows)
if __name__=='__main__':main()
