"""Check that matching T and F files were actually different. No new predictions or risk tests."""
from common50 import *
from score48 import coefficient

def main():
    ready()
    rows=[]
    for tag in tags:
        d=old.sample(tag)
        i=select(d,tag)
        mask=d["p"][i]==2
        for key in changed:
            t=prev.get(tag,key,i)[0].astype(float)
            f=get(tag,key,i)[0].astype(float)
            diff=(t-f)[:,mask]
            coeff=coefficient(key)[:,:,-2:].transpose(2,1,0)[:,None]
            changed_counts=np.any(diff!=0,axis=(2,3)).sum(1)
            assert (changed_counts>0).all() and np.isfinite(diff).all()
            # Max absolute numerical differences only, with no unit conversion across outputs.
            # These are integrity checks. They are not response errors or effect sizes.
            rows.append([tag,key,mask.sum(),*changed_counts,*abs(diff).max(axis=(1,2,3)),abs((diff*coeff).sum(0)).max()])
    write("cache",rows,"clock model windows fine_changed coarse_changed fine_max_abs coarse_max_abs combined_max_abs")
    print("Distinct paired caches",len(rows))
if __name__=="__main__":main()
