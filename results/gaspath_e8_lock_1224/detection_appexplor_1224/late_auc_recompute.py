# t6 补充：晚段/全段/早期 AUC 对比（joint both vs E8 原方案），独立重算核实 captain 数值。
# 口径（captain 指定，与主表 per-unit mean 协议不同，单独标注）：
#   三种子残差先平均（ensemble）→ s=abs(robust(e,va)).max(1) → 测试窗 pooled AUC；
#   healthy=te&~y；full=y；early=y&(u[:,4]<.1)；late=y&~early；measures.auc 原样。
# 不调参/不重训。E8 用主残差 e8（判断点重构残差映射回 E1 归一化 Y 空间，与 joint 同空间公平比较）。
import sys, os, json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
J = ROOT / 'joint_1224'; E = ROOT / 'e8_1224'
os.chdir(J); sys.path.insert(0, str(J))
import measures as M
FAMS = ['DS02', 'DS04', 'HPC', 'HPTLPT']

# captain  published (4-decimal) for verification
CAP = {
 'joint_both': {'DS02': (0.8838, 0.6066, 0.9136), 'DS04': (0.7325, 0.4827, 0.7605),
                'HPC': (0.9244, 0.5810, 0.9625), 'HPTLPT': (0.9481, 0.6203, 0.9842)},
 'E8_orig':    {'DS02': (0.8236, 0.5096, 0.8573), 'DS04': (0.6485, 0.4865, 0.6667),
                'HPC': (0.8082, 0.5039, 0.8420), 'HPTLPT': (0.8603, 0.5420, 0.8954)}}

def auc_triple(f, e):
    u, va, te, dyn, y, secs = M.data(f)
    s = np.abs(M.robust(e, va)).max(1)
    h = te & ~y
    full = te & y
    early = te & y & (u[:, 4] < .1)
    late = te & y & ~ (u[:, 4] < .1)
    return M.auc(s[h], s[full]), M.auc(s[h], s[early]), M.auc(s[h], s[late])

rows = []
for f in FAMS:
    ej = np.mean([np.load(J / (f + '.both_' + str(k) + '.npy')) for k in [42, 123, 789]], 0)
    ee = np.mean([np.load(E / (f + '.e8_' + str(k) + '.npy')) for k in [42, 123, 789]], 0)
    assert np.isfinite(ej).all() and np.isfinite(ee).all()
    for scheme, e in [('joint_both', ej), ('E8_orig', ee)]:
        full, early, late = auc_triple(f, e)
        cf, ce, cl = CAP[scheme][f]
        ok = (round(full, 4) == cf and round(early, 4) == ce and round(late, 4) == cl)
        rows.append({'family': f, 'scheme': scheme, 'fullAUC': full, 'earlyAUC': early, 'lateAUC': late,
                     'captain_full': cf, 'captain_early': ce, 'captain_late': cl,
                     'match_4dp': ok})
df = pd.DataFrame(rows)
df.to_csv(HERE / 'late_full_early_auc.csv', index=False)
print(df.round(6).to_string(index=False))
assert df['match_4dp'].all(), df[~df['match_4dp']]
print('\nPASS: all 24 values round to captain published 4-decimal numbers (full-precision recomputed).')

# late advantage (joint - E8)
piv = df.pivot(index='family', columns='scheme', values=['fullAUC', 'earlyAUC', 'lateAUC'])
adv = pd.DataFrame({
    'late_advantage': piv['lateAUC']['joint_both'] - piv['lateAUC']['E8_orig'],
    'full_advantage': piv['fullAUC']['joint_both'] - piv['fullAUC']['E8_orig'],
    'early_advantage': piv['earlyAUC']['joint_both'] - piv['earlyAUC']['E8_orig']})
adv.to_csv(HERE / 'late_auc_advantage.csv')
print('\njoint - E8 advantage:\n', adv.round(4).to_string())
print('\nlate advantage range: +%.3f ~ +%.3f' % (adv['late_advantage'].min(), adv['late_advantage'].max()))
print('DONE')