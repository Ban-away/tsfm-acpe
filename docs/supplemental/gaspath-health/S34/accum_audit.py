"""Independent single-path rolling reconstruction and constrained empirical curve checks."""
from accum34 import D,R,slow33,signal,windows,check_existing,write
import pandas as pd
import numpy as np
import fcntl

def main():
    guard=(R/'accum_audit.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    slow33.write=check_existing
    x,G,g,a,p,j,models,Q,use,threshold,ng,t0=slow33.prepare()
    start,at,inc=windows(x,G,g,a,p,j,models,ng,t0,34)
    te=p[start]==2
    segs=g[start[te]]
    weight=slow33.wt(segs)
    raw=signal(models['level'][3],models['matched'][3],True,g[j])
    df=pd.read_csv(D/'accum_summary.csv')
    estimates={}
    for k in raw:
        scores=[]
        for sign in [-1,0,1]:
            q=raw[k][at[te]]+sign*inc[k]
            scores.append(np.minimum(abs(q[:,1:]),abs(q[:,:-1]))*np.sign(q[:,1:])*(q[:,1:]*q[:,:-1]>0))
        peaks=abs(scores[1]).max(1)
        cuts=np.unique(peaks)
        lo=next(b for b in cuts if weight@(peaks>b)<=.10+1.e-12)
        hi=cuts[np.where(cuts==lo)[0].item()-1]
        left=weight@(peaks>lo);right=weight@(peaks>hi)
        assert left<=.1+1.e-12 and right>.1
        ratio=(.1-left)/(right-left)
        error=[]
        for amp in [.5,1.]:
            yy=0.
            for c,w in ((lo,1-ratio),(hi,ratio)):
                for s in [-1,1]:
                    y=raw[k][at[te]]+s*amp*inc[k]
                    val=np.minimum(abs(y[:,1:]),abs(y[:,:-1]))*np.sign(y[:,1:])*(y[:,1:]*y[:,:-1]>0)
                    ok=np.zeros(len(y))
                    for f,row in enumerate(val):
                        over=row[abs(row)>c]
                        ok[f]=int(peaks[f]<=c and len(over)>0 and s*over[0]>0)
                    yy+=.5*w*(weight@ok)
            target=df.query("method==@k and rule=='descriptive10' and amp==@amp and metric=='response'").point.item()
            error.append(abs(yy-target))
        assert max(error)<1e-8
        estimates[k]=[k,left,right,max(error)]
    z=x['y']-np.load('runs/s31_codex/estimates.npz')['plain']
    # Rebuild complete EWMA path at each sampled onset using matrix convolution of temperature readings.
    maximum=0.
    for b,st in enumerate(start[te]):
        k=g[st]
        loc=np.arange(t0[k],st+34)
        base=z[loc].copy()
        t=x['minute'][loc]-x['minute'][st]
        base+=np.clip((t[:,None]+np.arange(64)+.5)/1440.,0.,1.).mean(1)
        ref=z[loc[31]]-models['level'][3][np.searchsorted(j,loc[31])]
        q=base[31:]-ref
        w=models['matched'][2][np.searchsorted(j,loc[31:])]
        now=np.convolve(base,np.ones(4)/4,'valid')[28:]
        old=np.lib.stride_tricks.sliding_window_view(base,10)[:len(q),::-1]
        d=now-np.einsum('ij,ij->i',w,old)
        def last(v,h):
            r=np.exp(-65/(60*h));x=np.arange(len(v))
            return (np.convolve(v,(1-r)*r**x)[:len(v)]+v[0]*r**(x+1))[-35:]
        score=(last(q,12)+last(d,4))/2
        expected=raw['dual'][at[te][b]]+inc['dual'][b]
        maximum=max(maximum,abs(score-expected).max())
    assert maximum<1.e-8
    write('accum_curve',list(estimates.values()),'method lower_background upper_background max_difference')
    write('accum_path',[[len(segs),len(set(segs)),maximum]],'starts groups max_difference')
    print(maximum)
if __name__=='__main__':main()
