"""E8 steelman sensitivity evaluation: identical measures.score protocol; three-way comparison
E1 joint(both) vs main E8(8100 steps) vs sensitivity E8(24300 steps) on DS02/DS04.
CWD=e8_sens_1224 (sibling of dyn_1360226/role_pilot_0040422 so measures relative paths resolve).
"""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np, pandas as pd
sys.path.insert(0, '/root/autodl-tmp/joint_1224')
import measures
OUT = '/root/autodl-tmp/e8_sens_1224'; MAIN = '/root/autodl-tmp/e8_1224'; JOINT = '/root/autodl-tmp/joint_1224'
FAMS = ['DS02', 'DS04']; SEEDS = [42, 123, 789]
COLS = 'seed family model unit err dynerr lowerr nearerr auc dynauc earlyauc fpr dynfpr early_tpr alarms fp100 earlyhit by10 by20 hit hours thr healthy_n'.split()
def load_variant(f, variant, seed):
    suf = {'e8sens': '.npy', 'e8senswin': '.win.npy', 'e8sensorig': '.orig.npy'}[variant]
    e = np.load(f'{OUT}/{f}.e8sens_{seed}{suf}')
    assert np.isfinite(e).all()
    if variant == 'e8sensorig':
        assert e.ndim == 1; e = np.repeat(e[:, None], 5, axis=1)
    return e
rows = []; missing = []
for f in FAMS:
    parts = measures.data(f)
    close = np.load('/root/autodl-tmp/verify_4330039/' + f + '.range.npz')['strength'] == 0
    n_ev = len(np.load('/root/autodl-tmp/dyn_1360226/' + f + '.meta.npz')['info'])
    for variant in ['e8sens', 'e8senswin', 'e8sensorig']:
        arr = []
        for s in SEEDS:
            try:
                e = load_variant(f, variant, s); assert e.shape == (n_ev, 5); arr.append(e)
            except FileNotFoundError:
                missing.append(f'{f}.{variant}.{s}'); continue
            rows.extend([[s] + r for r in measures.score(f, variant, e, parts, close)])
        if len(arr) == 3:
            rows.extend([[0] + r for r in measures.score(f, variant, np.mean(arr, 0), parts, close)])
if missing: print('MISSING', missing); sys.exit(2)
df = pd.DataFrame(rows, columns=COLS)
for h in [10, 20]: df['clean' + str(h)] = df['by' + str(h)] * (df.alarms == 0)
df.to_csv(f'{OUT}/sens_unit.csv', index=False)
df['type'] = np.where(df.seed == 0, 'ensemble', 'mean')
m = df.groupby(['family', 'model', 'type']).mean(numeric_only=True); m.to_csv(f'{OUT}/sens_methods.csv')
df.groupby(['family', 'model', 'seed']).mean(numeric_only=True).to_csv(f'{OUT}/sens_seeds.csv')
cost = []
for f in FAMS:
    for s in SEEDS:
        cfg = json.load(open(f'{OUT}/{f}.e8sens_{s}.config.json')); tj = json.load(open(f'{OUT}/{f}.e8sens_{s}.train.json'))
        cost.append([f, s, cfg['EP'], cfg['total_steps'], cfg['train_seconds'], cfg['eval_seconds'], tj['val_e_end_mae']])
pd.DataFrame(cost, columns='family seed ep total_steps train_s eval_s val_mae'.split()).to_csv(f'{OUT}/sens_cost.csv', index=False)

# ---- three-way comparison ----
KEY = ['err', 'dynerr', 'earlyauc', 'fp100', 'by10', 'by20', 'clean10']
sens = m.xs('mean', level=2); sens = sens[sens.index.get_level_values(1) == 'e8sens']
main = pd.read_csv(MAIN + '/e8_methods.csv'); main = main[(main.model == 'e8') & (main.type == 'mean')].set_index('family')
e1 = pd.read_csv(JOINT + '/final.csv'); e1 = e1[(e1.model == 'both') & (e1.type == 'mean')].set_index('family')
comp = []
for f in FAMS:
    for label, src in [('e1_joint_both', e1), ('e8_main_8100', main), ('e8_sens_24300', sens)]:
        row = src.loc[f] if label != 'e8_sens_24300' else src.loc[(f, 'e8sens')]
        comp.append([f, label] + [float(row[k]) for k in KEY])
cdf = pd.DataFrame(comp, columns=['family', 'model'] + KEY)
cdf.to_csv(f'{OUT}/sens_comparison.csv', index=False)
print('--- three-way comparison (seed->unit equal weight) ---')
print(cdf.round(5).to_string(index=False))
# caught-up flag: sens err within 10% of E1 AND sens by10 >= E1 by10
print('--- caught-up assessment ---')
for f in FAMS:
    s = cdf[(cdf.family == f) & (cdf.model == 'e8_sens_24300')].iloc[0]
    j = cdf[(cdf.family == f) & (cdf.model == 'e1_joint_both')].iloc[0]
    caught = (s.err <= j.err * 1.10) and (s.by10 >= j.by10)
    print(f, 'sens_err', round(s.err, 5), 'e1_err', round(j.err, 5), 'sens_by10', s.by10, 'e1_by10', j.by10,
          'sens_earlyauc', round(s.earlyauc, 4), 'e1_earlyauc', round(j.earlyauc, 4), 'CAUGHT_UP', bool(caught))
print('SENS_EVAL_DONE')
