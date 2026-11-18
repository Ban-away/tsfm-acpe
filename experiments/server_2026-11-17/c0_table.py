import json, glob
import numpy as np
from scipy import stats as st
runs={}
for f in sorted(glob.glob('/root/autodl-tmp/c0jsons/*.json')):
    d=json.load(open(f))
    if d.get('primary_fixed') and d['arm'] in ('A_none','B_corrected','D_film'):
        runs[(d['arm'],d['seed'])]=d['primary_fixed']
        print(f.split('/')[-1], d['arm'], d['seed'], 'comp5=%.4f'%d['primary_fixed']['composite_5'], 'thr=%.5f'%d['primary_fixed']['threshold'])
seeds=[42,123,456,789,2024]
print()
res={}
for arm in ['A_none','B_corrected','D_film']:
    v=[runs[(arm,s)]['composite_5'] for s in seeds]
    res[arm]=v
    print(arm,'mean=%.4f sd0=%.4f'%(np.mean(v),np.std(v)),[round(x,4) for x in v])
def paired(x,y):
    a=np.array(x); b=np.array(y); df=a-b
    t,p=st.ttest_rel(a,b); dz=df.mean()/df.std(ddof=1)
    return df.mean(),t,p,dz
print()
pvals={}
for x,y,name in [('D_film','B_corrected','D-B'),('D_film','A_none','D-A')]:
    m,t,p,dz=paired(res[x],res[y]); pvals[name]=p
    print('%s: diff=%+.4f t=%.3f p=%.4f d_z=%.2f'%(name,m,t,p,dz))
# Holm (2 comparisons, sorted asc)
items=sorted(pvals.items(), key=lambda kv: kv[1])
print('Holm:', {k: round(min(1,(2-i)*v),4) for i,(k,v) in enumerate(items)})
print()
for arm in ['A_none','B_corrected','D_film']:
    for met in ['f1','fpr','auc_full']:
        v=[runs[(arm,s)][met] for s in seeds]
        print(arm,met,'mean=%.4f'%np.mean(v))
