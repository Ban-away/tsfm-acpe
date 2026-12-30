"""Exact discrete identity for the *specified* first-order model, not a turbine simulator."""
from math import exp
def propagate(x,tau,start):
    a=exp(-1/tau)
    y=start
    seq=[]
    for u in x:
        y=a*y+(1-a)*u
        seq.append(y)
    endpoint=a**len(x)*start+(1-a)*sum(a**(len(x)-1-i)*u for i,u in enumerate(x))
    mean=sum(x)/len(x)-a*(endpoint-start)/((1-a)*len(x))
    assert abs(y-endpoint)<1e-12 and abs(mean-sum(seq)/len(seq))<1e-12
    return y,mean
def main():
    for tau in (5,6,11):
        # Equal-duration unit pulses. The mean of the input and the final input are identical.
        x=[0.]*16
        x[1:5]=[1.]*4
        y=x[::-1]
        assert sum(x)==sum(y) and x[0]==y[0] and x[-1]==y[-1]
        f=propagate(x,tau,0)
        g=propagate(y,tau,0)
        assert f[0]<g[0] and f[1]>g[1]
        assert abs(propagate(x*5,tau,1)[0]-propagate(x*5,tau,0)[0]-exp(-80/tau))<1e-12
        print('scale, retention after 80, early (end,mean), late (end,mean)',tau,exp(-80/tau),f,g)
if __name__=='__main__':main()
