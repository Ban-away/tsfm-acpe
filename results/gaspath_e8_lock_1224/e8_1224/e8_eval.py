"""E8 evaluation: identical protocol to E1 (joint_1224/evaljoint.py + measures.score).
Runs with CWD=/root/autodl-tmp/e8_1224 so measures' relative ../dyn_1360226 and
../role_pilot_0040422 resolve. Recomputable from saved per-point residuals.
Variants:
  e8     primary: reconstruction residual at the 60-s judgment point, E1 normalized-Y space (N,5)
  e8win  auxiliary: window-mean absolute reconstruction residual, same space (N,5)
  e8orig auxiliary: original score (time-mean squared error -> channel max), tiled to (N,5)
Aggregation: per-seed unit rows -> mean over seeds per unit -> equal-weight mean over units.
"""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np, pandas as pd
sys.path.insert(0, '/root/autodl-tmp/joint_1224')
import measures

OUT = '/root/autodl-tmp/e8_1224'
FAMS = ['DS02', 'DS04', 'HPC', 'HPTLPT']; SEEDS = [42, 123, 789]
COLS = 'seed family model unit err dynerr lowerr nearerr auc dynauc earlyauc fpr dynfpr early_tpr alarms fp100 earlyhit by10 by20 hit hours thr healthy_n'.split()

def load_variant(f, variant, seed):
    if variant == 'e8': p = f'{OUT}/{f}.e8_{seed}.npy'
    elif variant == 'e8win': p = f'{OUT}/{f}.e8_{seed}.win.npy'
    elif variant == 'e8orig': p = f'{OUT}/{f}.e8_{seed}.orig.npy'
    else: raise ValueError(variant)
    e = np.load(p)
    assert np.isfinite(e).all(), p + ' non-finite'
    if variant == 'e8orig':
        assert e.ndim == 1
        e = np.repeat(e[:, None], 5, axis=1)   # identical channels -> robust/max reduces to the scalar score
    return e

rows = []; missing = []
for f in FAMS:
    parts = measures.data(f)
    close = np.load('/root/autodl-tmp/verify_4330039/' + f + '.range.npz')['strength'] == 0
    n_ev = len(np.load('/root/autodl-tmp/dyn_1360226/' + f + '.meta.npz')['info'])
    for variant in ['e8', 'e8win', 'e8orig']:
        arr = []
        for s in SEEDS:
            try:
                e = load_variant(f, variant, s)
                assert e.shape == (n_ev, 5), f'{f}.{variant}.{s} shape {e.shape} != {(n_ev,5)}'
                arr.append(e)
            except FileNotFoundError:
                missing.append(f'{f}.{variant}.{s}')
                continue
            rows.extend([[s] + row for row in measures.score(f, variant, e, parts, close)])
        if len(arr) == len(SEEDS):
            em = np.mean(arr, 0)
            rows.extend([[0] + row for row in measures.score(f, variant, em, parts, close)])
if missing:
    print('MISSING residuals:', missing); sys.exit(2)
df = pd.DataFrame(rows, columns=COLS)
for h in [10, 20]: df['clean' + str(h)] = df['by' + str(h)] * (df.alarms == 0)
df.to_csv(f'{OUT}/e8_unit.csv', index=False)
df['type'] = np.where(df.seed == 0, 'ensemble', 'mean')
m = df.groupby(['family', 'model', 'type']).mean(numeric_only=True)
m.to_csv(f'{OUT}/e8_methods.csv')
df.groupby(['family', 'model', 'seed']).mean(numeric_only=True).to_csv(f'{OUT}/e8_seeds.csv')
# cost / params summary
cost = []
for f in FAMS:
    for s in SEEDS:
        cfg = json.load(open(f'{OUT}/{f}.e8_{s}.config.json'))
        tj = json.load(open(f'{OUT}/{f}.e8_{s}.train.json'))
        cost.append([f, s, cfg['head_params'], cfg['enc_params'], cfg['film_params'],
                     cfg['EP'], cfg['total_steps'], cfg['train_seconds'], cfg['eval_seconds'],
                     tj['val_e_end_mae']])
pd.DataFrame(cost, columns='family seed head_params enc_params film_params ep total_steps train_s eval_s val_mae'.split()).to_csv(f'{OUT}/e8_cost.csv', index=False)
print(m.xs('mean', level=2)[['err', 'dynerr', 'nearerr', 'auc', 'earlyauc', 'fp100', 'by10', 'by20', 'clean10']].round(5).to_string())
print('E8_EVAL_DONE')
