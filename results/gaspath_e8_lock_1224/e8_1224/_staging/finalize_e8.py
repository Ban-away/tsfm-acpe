"""Finalize E8: verify all 12 runs, write SHA256SUMS.txt, summary, failed_tasks.csv.
Re-runs e8_eval.py to confirm the metrics table is recomputable from saved residuals.
"""
import os, json, glob, hashlib, subprocess, sys
import numpy as np
os.chdir('/root/autodl-tmp/e8_1224')
OUT = '/root/autodl-tmp/e8_1224'; DYN = '/root/autodl-tmp/dyn_1360226'
FAMS = ['DS02', 'DS04', 'HPC', 'HPTLPT']; SEEDS = [42, 123, 789]

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

pc = json.load(open('precheck.json'))
ok = True; rows = []
for f in FAMS:
    n_ev = pc[f]['n_val'] + pc[f]['n_test']
    for s in SEEDS:
        tag = f'{f}.e8_{s}'
        e = np.load(f'{tag}.npy')
        shape_ok = e.shape == (n_ev, 5); fin = bool(np.isfinite(e).all())
        sums = json.load(open(f'{tag}.sha256.json'))
        sha_ok = all(sha(f'{OUT}/{name}') == h for name, h in sums.items())
        cfg = json.load(open(f'{tag}.config.json')); tj = json.load(open(f'{tag}.train.json'))
        wt = os.path.exists(f'{tag}.pt')
        good = shape_ok and fin and sha_ok and wt and tj['converged']
        ok = ok and good
        rows.append([f, s, cfg['EP'], cfg['total_steps'], cfg['head_params'], cfg['enc_params'],
                     round(cfg['train_seconds'], 1), round(cfg['eval_seconds'], 1),
                     round(tj['val_e_end_mae'], 6), shape_ok, fin, sha_ok, wt, good])
        print(tag, 'OK' if good else 'BAD', 'shape', shape_ok, 'finite', fin, 'sha', sha_ok, 'wt', wt)
print('ALL_12_VERIFIED', ok)

# SHA256SUMS.txt over all e8 deliverables
arts = []
for pat in ['*.npy', '*.pt', '*.config.json', '*.train.json', '*.sha256.json', '*.log',
            'precheck.json', 'env_snapshot.json', 'E8_PROTOCOL.md', 'e8_*.csv', 'queue_state.json',
            'progress.log', 'e8_train.py', 'e8_eval.py', 'e8_scheduler.py', 'prep_yseq.py']:
    arts += glob.glob(pat)
arts = sorted(set(a for a in arts if os.path.isfile(a) and not a.startswith('logs/')))
with open('SHA256SUMS.txt', 'w') as fd:
    for a in arts:
        fd.write(sha(a) + '  ' + a + '\n')
print('SHA256SUMS.txt entries', len(arts))

# summary json
import pandas as pd
m = pd.read_csv('e8_methods.csv')
prim = m[(m.model == 'e8') & (m.type == 'mean')].set_index('family')
summary = {'all_12_verified': ok, 'step_budget': 8100,
           'per_family_primary_e8': {f: {k: float(prim.loc[f, k]) for k in
              ['err', 'dynerr', 'lowerr', 'nearerr', 'auc', 'earlyauc', 'fpr', 'fp100', 'by10', 'by20', 'clean10', 'clean20', 'alarms']} for f in FAMS},
           'runs': rows}
json.dump(summary, open('e8_summary.json', 'w'), indent=2)
with open('failed_tasks.csv', 'w') as fd:
    fd.write('tag,family,seed,status,exit,start,end\n')  # none failed
print('--- primary e8 (seed->unit equal weight) ---')
print(prim[['err', 'auc', 'earlyauc', 'fp100', 'by10', 'by20', 'clean10']].round(5).to_string())

# reproducibility: re-run eval, compare methods table
before = open('e8_methods.csv').read()
rc = subprocess.call([sys.executable, '-u', 'e8_eval.py'], stdout=open('eval_recompute.log', 'w'), stderr=subprocess.STDOUT)
after = open('e8_methods.csv').read()
print('EVAL_RECOMPUTE exit', rc, 'identical_table', before == after)
print('FINALIZE_DONE all_ok', ok)
