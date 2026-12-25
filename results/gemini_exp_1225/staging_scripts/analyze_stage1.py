import sys, glob, hashlib, json
sys.path.insert(0, '/root/autodl-tmp/gemini_exp_1225/code')
import numpy as np, pandas as pd
from pathlib import Path
pd.set_option('display.width', 240)
OUT = Path('/root/autodl-tmp/gemini_exp_1225')
fams = ['DS02','DS04','HPC','HPTLPT']

e0 = pd.read_csv(OUT/'e0_baselines/e0_summary.csv')
fz = e0[e0.method=='full_zero_withD'].set_index('family')['dynerr']
jz = e0[e0.method=='joint_both'].set_index('family')['dynerr']

e1 = pd.read_csv(OUT/'e1_attention_physics/e1_summary.csv')
print('=== E1 dynerr by arm (full_zero_withD ref) ===')
p = e1.pivot_table(index='family', columns='method', values='dynerr')
print(p.round(5).to_string())
print('full_zero_withD:', fz.round(5).to_dict())
print('A5_full_phys vs A0_base dynerr delta:')
print((p['A5_full_phys']-p['A0_base']).round(5).to_string())
print('A5_full_phys vs full_zero_withD (neg=better):')
print((p['A5_full_phys']-fz).round(5).to_string())
print('E1 lateauc_p1 A5:', e1[e1.method=='A5_full_phys'].set_index('family')['lateauc_p1'].round(4).to_dict())

e2 = pd.read_csv(OUT/'e2_slow_fast/e2_summary.csv')
print('\n=== E2 dynerr by arm ===')
p2 = e2.pivot_table(index='family', columns='method', values='dynerr')
print(p2.round(5).to_string())
print('B5_flagship vs full_zero_withD (neg=better):')
b5 = [c for c in p2.columns if c.startswith('B5')][0]
b3 = [c for c in p2.columns if c.startswith('B3')][0]
b1 = [c for c in p2.columns if c.startswith('B1')][0]
b0 = [c for c in p2.columns if c.startswith('B0')][0]
print((p2[b5]-fz).round(5).to_string())
print('B3 pretrained vs B1 random dynerr (neg=pretrained better):')
print((p2[b3]-p2[b1]).round(5).to_string())
print('B3 pretrained vs B0 pure-LPV dynerr:')
print((p2[b3]-p2[b0]).round(5).to_string())
print('E2 lateauc_p1 B5:', e2[e2.method==b5].set_index('family')['lateauc_p1'].round(4).to_dict())

e4 = pd.read_csv(OUT/'e4_hetero_trend/e4_summary.csv')
tra = pd.read_csv(OUT/'e4_hetero_trend/e4_tra_fp_audit.csv')
print('\n=== E4 TRA dyn_fp_share (D0 vs D1 hetero) ===')
pt = tra.pivot_table(index='family', columns='method', values='dyn_fp_share')
print(pt.round(4).to_string())
print('D1 hetero dyn_fp_share reduction vs D0 (pos=reduction):')
print((pt['D0_L1_no_hetero']-pt['D1_hetero_only']).round(4).to_string())
print('E4 dynerr D0/D1/D3:')
print(e4.pivot_table(index='family', columns='method', values='dynerr').round(5).to_string())

tr = pd.read_csv(OUT/'e4_hetero_trend/e4_trend_summary.csv')
print('\n=== E4 trend: inst vs best cumulative at fp100<=1.0 (by10/clean10) ===')
sub = tr[tr.budget_fp100==1.0]
# method format: {vname}__{detector}__b{budget}
sub = sub.copy()
sub['detector'] = sub.method.str.split('__').str[1]
sub['vname'] = sub.method.str.split('__').str[0]
agg = sub.groupby(['family','vname','detector']).agg(by10=('by10','mean'), clean10=('clean10','mean'), fp100=('fp100','mean')).reset_index()
for fam in fams:
    for v in ['D1_hetero_only']:
        s = agg[(agg.family==fam)&(agg.vname==v)]
        inst = s[s.detector=='inst'][['by10','clean10','fp100']].values
        best = s.sort_values('by10', ascending=False).head(3)[['detector','by10','clean10','fp100']]
        print(fam, v, 'inst=', np.round(inst,3).tolist(), 'top3=', best.values.tolist())

# SHA256SUMS per experiment dir
for d in ['e1_attention_physics','e2_slow_fast','e4_hetero_trend']:
    dd = OUT/d
    lines=[]
    for f in sorted(dd.rglob('*')):
        if f.is_file() and f.name!='SHA256SUMS.txt':
            h=hashlib.sha256(f.read_bytes()).hexdigest()
            lines.append(f'{h}  {f.relative_to(dd).as_posix()}')
    (dd/'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n')
    print(f'SHA256 {d}: {len(lines)} files')
print('ANALYSIS_DONE')
