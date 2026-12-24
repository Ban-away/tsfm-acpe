# E2 fair-comparison aggregation under the frozen primary protocol (CPU, read-only on archives).
# Schemes: joint_both (joint_1224 both) / external_fullzero (stage5_1224 full-zero, the external
#          constant-reference arm used by E1 evaljoint and age_1224) / external_fullscale (secondary)
#          / original_e8 (e8_1224, t2) / base (E1 reference).
# Protocol: measures.score per-seed metrics -> equal-weight units (final.csv type='mean'),
#           P99 healthy-validation threshold, 3 consecutive same-flight exceedances, flight-boundary
#           reset, 6000 points/100h. E8 evaluated with the same measures.score (t2).
# NOTE: task text labelled the external arm 'chronos-fixed'; audit of age_1224 code shows the
#       external constant reference is full-zero (chronos-fixed is a 3000-window fixed-query control).
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # 公开数据与模型设计
OUT = Path(__file__).resolve().parent
FAMS = ['DS02', 'DS04', 'HPC', 'HPTLPT']
NC = ['DS02', 'DS04']
AG = ['HPC', 'HPTLPT']

final = pd.read_csv(ROOT / 'joint_1224' / 'final.csv')
mean = final[final['type'] == 'mean'].copy()
stage5 = pd.read_csv(ROOT / 'stage5_1224' / 'methods.csv')

# cross-check: full-zero/full-scale in joint final.csv must equal stage5 methods.csv (same protocol)
xcheck = []
for arm in ['full-zero', 'full-scale']:
    a = mean[mean['model'] == arm].set_index('family')
    b = stage5[stage5['model'] == arm].set_index('family')
    for col in ['err', 'dynerr', 'fp100', 'alarms', 'by10', 'by20', 'clean10', 'hours', 'earlyauc', 'auc']:
        d = float(np.nanmax(np.abs(a[col].values - b[col].values)))
        xcheck.append({'arm': arm, 'col': col, 'max_abs_diff': d})
xc = pd.DataFrame(xcheck)
print('stage5 vs final.csv cross-check max diff:', xc['max_abs_diff'].max())
assert xc['max_abs_diff'].max() < 1e-6, xc

rows = []
def add(scheme, source, fam, r):
    rows.append({'scheme': scheme, 'source': source, 'family': fam,
                 'dynerr': r['dynerr'], 'err': r['err'], 'fp100': r['fp100'], 'alarms': r['alarms'],
                 'clean10': r['clean10'], 'by10': r['by10'], 'by20': r['by20'],
                 'hours': r['hours'], 'earlyauc': r['earlyauc'], 'auc': r['auc']})

for arm, scheme in [('both', 'joint_both'), ('full-zero', 'external_fullzero'),
                    ('full-scale', 'external_fullscale'), ('base', 'e1_base'), ('q', 'e1_q'), ('c', 'e1_c')]:
    for fam in FAMS:
        r = mean[(mean['model'] == arm) & (mean['family'] == fam)].iloc[0]
        add(scheme, 'joint_1224/final.csv(mean)', fam, r)

# E8: local e8_methods.csv synced from server (runner verified SHA256 against SHA256SUMS.txt).
# Primary interface = model 'e8', type 'mean' (decision-point per-channel reconstruction residual
# mapped back to E1 normalized Y space, measures.score reused verbatim per t2/E8_PROTOCOL.md §4-5).
# 'e8orig' = literal original anomaly score (mean squared recon error over time -> channel max).
e8csv = ROOT / 'e8_1224' / 'e8_methods.csv'
assert e8csv.exists(), 'e8_methods.csv missing; runner sync required'
e8 = pd.read_csv(e8csv)
e8m = e8[(e8['model'] == 'e8') & (e8['type'] == 'mean')].set_index('family')
e8o = e8[(e8['model'] == 'e8orig') & (e8['type'] == 'mean')].set_index('family')
# integrity: methods(mean) must equal unit-level equal-weight aggregation over the 3 real seeds
# (seed=0 rows are the residual-ensemble variant and must be excluded); ensemble checked separately.
e8u = pd.read_csv(ROOT / 'e8_1224' / 'e8_unit.csv')
cols = ['err', 'dynerr', 'fp100', 'alarms', 'by10', 'by20', 'clean10', 'hours', 'earlyauc', 'auc']
agg = e8u[(e8u['model'] == 'e8') & (e8u['seed'].isin([42, 123, 789]))].groupby('family').mean(numeric_only=True)
ens = e8u[(e8u['model'] == 'e8') & (e8u['seed'] == 0)].groupby('family').mean(numeric_only=True)
e8e = e8[(e8['model'] == 'e8') & (e8['type'] == 'ensemble')].set_index('family')
for col in cols:
    d = float(np.nanmax(np.abs(agg[col].values - e8m[col].values)))
    assert d < 1e-6, ('e8 methods(mean) vs unit aggregation mismatch', col, d)
    d2 = float(np.nanmax(np.abs(ens[col].values - e8e[col].values)))
    assert d2 < 1e-6, ('e8 methods(ensemble) vs unit mismatch', col, d2)
summ = json.load(open(ROOT / 'e8_1224' / 'e8_summary.json', encoding='utf-8'))
assert summ['all_12_verified'] is True
for fam in FAMS:
    for col, v in summ['per_family_primary_e8'][fam].items():
        assert abs(e8m.loc[fam, col] - v) < 1e-6, ('e8 summary mismatch', fam, col)
print('E8 integrity: methods==unit-aggregation, summary.json matches, all_12_verified=True')
for fam in FAMS:
    add('original_e8', 'e8_1224/e8_methods.csv(e8,mean)', fam, e8m.loc[fam])
    add('original_e8orig_score', 'e8_1224/e8_methods.csv(e8orig,mean)', fam, e8o.loc[fam])

comp = pd.DataFrame(rows)
comp.to_csv(OUT / 'e2_comparison.csv', index=False)
print(comp.round(5).to_string(index=False))

# E2 selection criteria (task list): candidate vs control
# c1 dynerr not worse in all 4; c2 dynerr improved in >=2; c3 fp100 not increased in DS02 & DS04;
# c4 clean10 improved in >=1 NC and >=1 AG family.
def criteria(cand, ctrl):
    a = comp[comp.scheme == cand].set_index('family')
    b = comp[comp.scheme == ctrl].set_index('family')
    if a['dynerr'].isna().any() or b['dynerr'].isna().any():
        return {'candidate': cand, 'control': ctrl, 'c1_error_not_worse_x4': 'pending_dynerr',
                'c2_improved_ge2': 'pending_dynerr',
                'c3_fp100_DS02_DS04_not_increased': bool(all(a.loc[f, 'fp100'] <= b.loc[f, 'fp100'] + 1e-9 for f in NC)),
                'c4_clean10_up_NC_and_AG': 'pending' if a['clean10'].isna().any() else bool(
                    any(a.loc[f, 'clean10'] > b.loc[f, 'clean10'] for f in NC) and
                    any(a.loc[f, 'clean10'] > b.loc[f, 'clean10'] for f in AG)),
                'all_pass': 'pending'}
    c1 = bool(all(a.loc[f, 'dynerr'] <= b.loc[f, 'dynerr'] + 1e-9 for f in FAMS))
    c2 = bool(sum(a.loc[f, 'dynerr'] < b.loc[f, 'dynerr'] - 1e-9 for f in FAMS) >= 2)
    c3 = bool(all(a.loc[f, 'fp100'] <= b.loc[f, 'fp100'] + 1e-9 for f in NC))
    c4 = bool(any(a.loc[f, 'clean10'] > b.loc[f, 'clean10'] for f in NC) and
              any(a.loc[f, 'clean10'] > b.loc[f, 'clean10'] for f in AG))
    return {'candidate': cand, 'control': ctrl, 'c1_error_not_worse_x4': c1, 'c2_improved_ge2': c2,
            'c3_fp100_DS02_DS04_not_increased': c3, 'c4_clean10_up_NC_and_AG': c4,
            'all_pass': bool(c1 and c2 and c3 and c4)}

pairs = [('joint_both', 'external_fullzero'), ('external_fullzero', 'joint_both'),
         ('joint_both', 'e1_base'), ('external_fullzero', 'e1_base'),
         ('joint_both', 'original_e8'), ('external_fullzero', 'original_e8')]
# NOTE: original_e8orig_score is kept in e2_comparison.csv for reference only; its err/dynerr are
# standardized reconstruction-MSE scores, NOT Y-space response errors, so they are not comparable
# and are excluded from the criteria matrix.
crit = pd.DataFrame([criteria(c, k) for c, k in pairs])
crit.to_csv(OUT / 'e2_criteria.csv', index=False)
print('\nE2 criteria matrix:\n', crit.to_string(index=False))

# Secondary: age_1224 protocol (ensemble residuals, evaluation from flight 6, P99, 3-consecutive).
# Different protocol from the frozen primary one — labelled explicitly, not mixed into the main table.
age_rows = []
for src, tag in [('summary.csv', 'end'), ('noise_summary.csv', 'scaledEnd')]:
    q = pd.read_csv(ROOT / 'age_1224' / src)
    q = q[(q['variant'] == tag) & (q['rule'] == 'p99')]
    for r in q.itertuples():
        age_rows.append({'protocol': 'age_1224(ensemble,from_flight6)', 'source': 'age_1224/' + src,
                         'family': r.family, 'model': r.model, 'variant': tag,
                         'alarms': r.alarms, 'fp100': r.fp100, 'by10': r.by10, 'clean10': r.clean10,
                         'clean20': r.clean20, 'hit': r.hit, 'auc10': r.auc10})
age = pd.DataFrame(age_rows)
age.to_csv(OUT / 'e2_age_protocol.csv', index=False)
print('\nage protocol secondary table:\n', age.round(4).to_string(index=False))

status = json.load(open(ROOT / 'age_1224' / 'status.json'))
print('\nage_1224 status.json:', status)

# SHA256 re-verification of synced E8 small files against server SHA256SUMS.txt
import hashlib
sums = {}
for line in open(ROOT / 'e8_1224' / 'SHA256SUMS.txt', encoding='utf-8'):
    parts = line.split()
    if len(parts) == 2:
        sums[parts[1].lstrip('*')] = parts[0]
checked = 0
for p in sorted((ROOT / 'e8_1224').iterdir()):
    if p.name in sums:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == sums[p.name], ('SHA256 mismatch', p.name)
        checked += 1
print(f'E8 synced-file SHA256 re-verified: {checked} files match SHA256SUMS.txt')
print('\nE8 source used: e8_1224/e8_methods.csv (e8 mean primary; e8orig mean secondary)')