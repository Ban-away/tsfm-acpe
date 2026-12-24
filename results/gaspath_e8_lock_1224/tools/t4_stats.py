# t4 integrator: independent statistical re-verification + canonical metrics artifacts.
# Frozen aggregation authority: joint_1224/evaljoint.py line 15
#   m = df.groupby(['family','model','type']).mean(numeric_only=True)
# i.e. equal-weight mean over (seed,unit) rows, NaN skipped. For NaN-free balanced columns this is
# identical to seed-first-per-unit then equal-weight-over-units (verified below). 'hours' (reference
# only) has mixed detection across seeds: frozen convention = mean over detected (unit,seed) rows.
# 'thr' in unit CSVs is stored rounded (6 decimals); family thr = mean of per-seed thresholds,
# so recomputation from rounded unit values differs by <=2e-5 (storage rounding, not aggregation).
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\燃机退化研究路线论证_20261223\公开数据与模型设计")
STG = ROOT / '_t4_staging'
FAMS = ['DS02', 'DS04', 'HPC', 'HPTLPT']
SEEDS = [42, 123, 789]
MC = ['err', 'dynerr', 'lowerr', 'nearerr', 'auc', 'dynauc', 'earlyauc', 'fpr', 'dynfpr',
      'early_tpr', 'alarms', 'fp100', 'earlyhit', 'by10', 'by20', 'hit', 'hours', 'thr',
      'healthy_n', 'clean10', 'clean20']
E2C = ['dynerr', 'err', 'fp100', 'alarms', 'clean10', 'by10', 'by20', 'hours', 'earlyauc', 'auc']
report = {'checks': [], 'outputs': [], 'notes': [
    'frozen aggregation = evaljoint.py groupby(family,model,type).mean(skipna) over (seed,unit) rows',
    'hours: reference-only; mixed detection across seeds -> frozen mean over detected (unit,seed) rows',
    'thr: unit CSVs store 6-decimal rounded per-seed thresholds; family-level recomputation tolerance 2e-5',
    'joint final.csv stored at 6 decimals -> comparison tolerance 1.1e-6',
]}

def check(name, a, b, cols, tol=1e-6, col_tol=None):
    col_tol = col_tol or {}
    diffs = {}
    for c in cols:
        x, y = a[c].astype(float), b[c].astype(float)
        both_nan = x.isna() & y.isna()
        d = float(np.nanmax(np.abs(x.values - y.values))) if not both_nan.all() else 0.0
        nan_mismatch = bool((x.isna() ^ y.isna()).any())
        t = col_tol.get(c, tol)
        diffs[c] = {'max_abs_diff': d, 'nan_pattern_mismatch': nan_mismatch, 'tol': t, 'ok': d < t and not nan_mismatch}
    ok = all(v['ok'] for v in diffs.values())
    worst = max(v['max_abs_diff'] for v in diffs.values())
    report['checks'].append({'check': name, 'ok': ok, 'max_abs_diff': worst, 'per_col': diffs})
    worst_col = max(diffs, key=lambda c: diffs[c]['max_abs_diff'])
    print(f"{'PASS' if ok else 'FAIL'} {name}: max_abs_diff={worst:.3e} (col={worst_col})")
    return ok

def per_unit_seed_mean(unit_df, model, seeds=SEEDS):
    d = unit_df[(unit_df['model'] == model) & (unit_df['seed'].isin(seeds))]
    return d.groupby(['family', 'unit'], as_index=False)[MC].mean()

def frozen_family_agg(unit_df, model, seeds=SEEDS):
    d = unit_df[(unit_df['model'] == model) & (unit_df['seed'].isin(seeds))]
    return d.groupby('family', as_index=False)[MC].mean()

def fam_index(df):
    return df.set_index('family').sort_index()

THR_TOL = {'thr': 2e-5}
allok = True

# ---------------- E8 ----------------
e8u = pd.read_csv(ROOT / 'e8_1224' / 'e8_unit.csv')
e8m = pd.read_csv(ROOT / 'e8_1224' / 'e8_methods.csv')
e8s = pd.read_csv(ROOT / 'e8_1224' / 'e8_seeds.csv')
e8summ = json.load(open(ROOT / 'e8_1224' / 'e8_summary.json', encoding='utf-8'))
e8_unit_rows, e8_fam_rows = [], []
for model in ['e8', 'e8orig', 'e8win']:
    pu = per_unit_seed_mean(e8u, model)
    pf = frozen_family_agg(e8u, model)
    ref = fam_index(e8m[(e8m['model'] == model) & (e8m['type'] == 'mean')])
    allok &= check(f'E8 {model} methods(mean) == frozen family agg', fam_index(pf), ref, MC, col_tol=THR_TOL)
    ts = pu.groupby('family', as_index=False)[MC].mean()
    cols_no_hours = [c for c in MC if c != 'hours']
    allok &= check(f'E8 {model} seed->unit two-stage == frozen (NaN-free cols)', fam_index(ts), fam_index(pf), cols_no_hours, col_tol=THR_TOL)
    ens = e8u[(e8u['model'] == model) & (e8u['seed'] == 0)].groupby('family', as_index=False)[MC].mean()
    refe = fam_index(e8m[(e8m['model'] == model) & (e8m['type'] == 'ensemble')])
    allok &= check(f'E8 {model} methods(ensemble) == seed0 unit mean', fam_index(ens), refe, MC, col_tol=THR_TOL)
    for s in SEEDS + [0]:
        if s == 0:
            ps, refs = ens, fam_index(e8s[(e8s['model'] == model) & (e8s['seed'] == 0)])
        else:
            ps = e8u[(e8u['model'] == model) & (e8u['seed'] == s)].groupby('family', as_index=False)[MC].mean()
            refs = fam_index(e8s[(e8s['model'] == model) & (e8s['seed'] == s)])
        allok &= check(f'E8 {model} seeds.csv seed={s} == unit equal-weight', fam_index(ps), refs, MC, col_tol=THR_TOL)
    pu_out = pu.copy(); pu_out.insert(0, 'agg', 'seed_mean'); pu_out.insert(0, 'model', model)
    e8_unit_rows.append(pu_out)
    enpu = e8u[(e8u['model'] == model) & (e8u['seed'] == 0)][['family', 'unit'] + MC].copy()
    enpu.insert(0, 'agg', 'residual_ensemble'); enpu.insert(0, 'model', model)
    e8_unit_rows.append(enpu)
    pf_out = pf.copy(); pf_out.insert(0, 'agg', 'seed_mean_unit_equal'); pf_out.insert(0, 'model', model)
    pf_out['n_units'] = pf_out['family'].map(pu.groupby('family').size()); pf_out['seeds'] = '42,123,789'
    e8_fam_rows.append(pf_out)
    en_out = ens.copy(); en_out.insert(0, 'agg', 'residual_ensemble'); en_out.insert(0, 'model', model)
    en_out['n_units'] = en_out['family'].map(pu.groupby('family').size()); en_out['seeds'] = 'ensemble(42,123,789)'
    e8_fam_rows.append(en_out)
prim = pd.DataFrame(e8summ['per_family_primary_e8']).T
prim.index.name = 'family'
e8mean = fam_index(e8m[(e8m['model'] == 'e8') & (e8m['type'] == 'mean')])
allok &= check('E8 summary.json per_family_primary_e8 == methods(e8,mean)', prim.sort_index(), e8mean, list(prim.columns))
assert e8summ['all_12_verified'] is True
report['checks'].append({'check': 'E8 summary all_12_verified', 'ok': True})
e8unit_out = pd.concat(e8_unit_rows, ignore_index=True)[['model', 'agg', 'family', 'unit'] + MC]
e8unit_out.to_csv(ROOT / 'e8_1224' / 'unit_metrics.csv', index=False)
e8met_out = pd.concat(e8_fam_rows, ignore_index=True)[['model', 'agg', 'family', 'n_units', 'seeds'] + MC]
e8met_out.to_csv(ROOT / 'e8_1224' / 'metrics.csv', index=False)
report['outputs'] += ['e8_1224/metrics.csv', 'e8_1224/unit_metrics.csv']

# ---------------- E1 joint ----------------
ju = pd.read_csv(ROOT / 'joint_1224' / 'final_unit.csv')
jf = pd.read_csv(ROOT / 'joint_1224' / 'final.csv')
j_unit_rows, j_fam_rows = [], []
JT = {'thr': 2e-5}
for model in ['base', 'both', 'c', 'q', 'full-zero', 'full-scale']:
    pu = per_unit_seed_mean(ju, model)
    pf = frozen_family_agg(ju, model)
    ref = fam_index(jf[(jf['model'] == model) & (jf['type'] == 'mean')])
    allok &= check(f'E1 {model} final(mean) == frozen family agg', fam_index(pf), ref, MC, tol=1.1e-6, col_tol=JT)
    ts = pu.groupby('family', as_index=False)[MC].mean()
    allok &= check(f'E1 {model} two-stage == frozen (NaN-free cols)', fam_index(ts), fam_index(pf), [c for c in MC if c != 'hours'], tol=1.1e-6, col_tol=JT)
    ens = ju[(ju['model'] == model) & (ju['seed'] == 0)].groupby('family', as_index=False)[MC].mean()
    refe = fam_index(jf[(jf['model'] == model) & (jf['type'] == 'ensemble')])
    allok &= check(f'E1 {model} final(ensemble) == seed0 unit mean', fam_index(ens), refe, MC, tol=1.1e-6, col_tol=JT)
    pu_out = pu.copy(); pu_out.insert(0, 'agg', 'seed_mean'); pu_out.insert(0, 'model', model)
    j_unit_rows.append(pu_out)
    enpu = ju[(ju['model'] == model) & (ju['seed'] == 0)][['family', 'unit'] + MC].copy()
    enpu.insert(0, 'agg', 'residual_ensemble'); enpu.insert(0, 'model', model)
    j_unit_rows.append(enpu)
    pf_out = pf.copy(); pf_out.insert(0, 'agg', 'seed_mean_unit_equal'); pf_out.insert(0, 'model', model)
    pf_out['n_units'] = pf_out['family'].map(pu.groupby('family').size()); pf_out['seeds'] = '42,123,789'
    j_fam_rows.append(pf_out)
    en_out = ens.copy(); en_out.insert(0, 'agg', 'residual_ensemble'); en_out.insert(0, 'model', model)
    en_out['n_units'] = en_out['family'].map(pu.groupby('family').size()); en_out['seeds'] = 'ensemble(42,123,789)'
    j_fam_rows.append(en_out)
ens = ju[(ju['model'] == 'jointReg') & (ju['seed'] == 0)].groupby('family', as_index=False)[MC].mean()
refe = fam_index(jf[(jf['model'] == 'jointReg') & (jf['type'] == 'ensemble')])
allok &= check('E1 jointReg final(ensemble) == seed0 unit mean', fam_index(ens), refe, MC, tol=1.1e-6, col_tol=JT)
enpu = ju[(ju['model'] == 'jointReg') & (ju['seed'] == 0)][['family', 'unit'] + MC].copy()
enpu.insert(0, 'agg', 'residual_ensemble'); enpu.insert(0, 'model', 'jointReg')
j_unit_rows.append(enpu)
en_out = ens.copy(); en_out.insert(0, 'agg', 'residual_ensemble'); en_out.insert(0, 'model', 'jointReg')
en_out['n_units'] = en_out['family'].map(ens.groupby('family').size()); en_out['seeds'] = 'ensemble(42,123,789)'
j_fam_rows.append(en_out)
s5m = pd.read_csv(ROOT / 'stage5_1224' / 'methods.csv')
for arm in ['full-zero', 'full-scale']:
    a = fam_index(jf[(jf['model'] == arm) & (jf['type'] == 'mean')])
    b = fam_index(s5m[s5m['model'] == arm])
    allok &= check(f'E1/stage5 cross-check {arm} final(mean)==stage5 methods', a, b, E2C)
junit_out = pd.concat(j_unit_rows, ignore_index=True)[['model', 'agg', 'family', 'unit'] + MC]
junit_out.to_csv(ROOT / 'joint_1224' / 'unit_metrics.csv', index=False)
jmet_out = pd.concat(j_fam_rows, ignore_index=True)[['model', 'agg', 'family', 'n_units', 'seeds'] + MC]
jmet_out.to_csv(ROOT / 'joint_1224' / 'metrics.csv', index=False)
report['outputs'] += ['joint_1224/metrics.csv', 'joint_1224/unit_metrics.csv']

# ---------------- E2 ----------------
comp = pd.read_csv(ROOT / 'e2_decision_1224' / 'e2_comparison.csv')
rows = []
def add(scheme, source, fam, r):
    rows.append({'scheme': scheme, 'source': source, 'family': fam, **{c: r[c] for c in E2C}})
for arm, scheme in [('both', 'joint_both'), ('full-zero', 'external_fullzero'),
                    ('full-scale', 'external_fullscale'), ('base', 'e1_base'), ('q', 'e1_q'), ('c', 'e1_c')]:
    for fam in FAMS:
        r = jf[(jf['model'] == arm) & (jf['type'] == 'mean') & (jf['family'] == fam)].iloc[0]
        add(scheme, 'joint_1224/final.csv(mean)', fam, r)
for fam in FAMS:
    r = e8m[(e8m['model'] == 'e8') & (e8m['type'] == 'mean') & (e8m['family'] == fam)].iloc[0]
    add('original_e8', 'e8_1224/e8_methods.csv(e8,mean)', fam, r)
    r = e8m[(e8m['model'] == 'e8orig') & (e8m['type'] == 'mean') & (e8m['family'] == fam)].iloc[0]
    add('original_e8orig_score', 'e8_1224/e8_methods.csv(e8orig,mean)', fam, r)
recomp = pd.DataFrame(rows)
key = ['scheme', 'family']
allok &= check('E2 comparison == independent reconstruction', recomp.set_index(key).sort_index(),
               comp.set_index(key).sort_index(), E2C)
recomp.to_csv(ROOT / 'e2_decision_1224' / 'metrics.csv', index=False)
report['outputs'].append('e2_decision_1224/metrics.csv')

def criteria(cand, ctrl):
    a = recomp[recomp.scheme == cand].set_index('family')
    b = recomp[recomp.scheme == ctrl].set_index('family')
    c1 = bool(all(a.loc[f, 'dynerr'] <= b.loc[f, 'dynerr'] + 1e-9 for f in FAMS))
    c2 = bool(sum(a.loc[f, 'dynerr'] < b.loc[f, 'dynerr'] - 1e-9 for f in FAMS) >= 2)
    c3 = bool(all(a.loc[f, 'fp100'] <= b.loc[f, 'fp100'] + 1e-9 for f in ['DS02', 'DS04']))
    c4 = bool(any(a.loc[f, 'clean10'] > b.loc[f, 'clean10'] for f in ['DS02', 'DS04']) and
              any(a.loc[f, 'clean10'] > b.loc[f, 'clean10'] for f in ['HPC', 'HPTLPT']))
    return {'candidate': cand, 'control': ctrl, 'c1_error_not_worse_x4': c1, 'c2_improved_ge2': c2,
            'c3_fp100_DS02_DS04_not_increased': c3, 'c4_clean10_up_NC_and_AG': c4,
            'all_pass': bool(c1 and c2 and c3 and c4)}
pairs = [('joint_both', 'external_fullzero'), ('external_fullzero', 'joint_both'),
         ('joint_both', 'e1_base'), ('external_fullzero', 'e1_base'),
         ('joint_both', 'original_e8'), ('external_fullzero', 'original_e8')]
crit = pd.DataFrame([criteria(c, k) for c, k in pairs])
crit_ref = pd.read_csv(ROOT / 'e2_decision_1224' / 'e2_criteria.csv')
boolcols = ['c1_error_not_worse_x4', 'c2_improved_ge2', 'c3_fp100_DS02_DS04_not_increased', 'c4_clean10_up_NC_and_AG', 'all_pass']
same = crit.reset_index(drop=True)[boolcols].equals(crit_ref.reset_index(drop=True)[boolcols]) and \
       crit[['candidate', 'control']].equals(crit_ref[['candidate', 'control']])
report['checks'].append({'check': 'E2 criteria matrix == recomputation', 'ok': bool(same)})
print(('PASS' if same else 'FAIL') + ' E2 criteria matrix == recomputation')
allok &= same

lock = json.load(open(ROOT / 'e2_decision_1224' / 'lock_conditions.json', encoding='utf-8'))
lm = lock['main_metrics']
lrows = [{'scheme': s, 'family': f, **v} for s, fs in lm.items() for f, v in fs.items()]
ldf = pd.DataFrame(lrows).set_index(key).sort_index()
recomp4 = recomp[recomp['scheme'].isin(lm.keys())].set_index(key).sort_index()
allok &= check('lock_conditions main_metrics == recomputation', ldf, recomp4, E2C)
assert lock['independent_validation'] == 'HOLD' and lock['formally_all_six_met'] is True
report['checks'].append({'check': 'lock_conditions HOLD + six formally met', 'ok': True})

s5u = pd.read_csv(ROOT / 'stage5_1224' / 'units.csv')
print('stage5 full-zero tags:', sorted(s5u[s5u['model'] == 'full-zero']['tag'].unique()))
u_rows = []
for scheme, model, src in [('joint_both', 'both', ju), ('e1_base', 'base', ju), ('original_e8', 'e8', e8u)]:
    pu = per_unit_seed_mean(src, model).copy(); pu.insert(0, 'scheme', scheme)
    u_rows.append(pu)
fz = s5u[s5u['tag'].isin(['full-zero_42', 'full-zero_123', 'full-zero_789'])].copy()
fz['seed'] = fz['tag'].str.split('_').str[-1].astype(int)
pu = per_unit_seed_mean(fz, 'full-zero').copy(); pu.insert(0, 'scheme', 'external_fullzero')
u_rows.append(pu)
e2unit = pd.concat(u_rows, ignore_index=True)[['scheme', 'family', 'unit'] + MC]
e2unit.to_csv(ROOT / 'e2_decision_1224' / 'unit_metrics.csv', index=False)
report['outputs'].append('e2_decision_1224/unit_metrics.csv')
for scheme in ['joint_both', 'e1_base', 'external_fullzero', 'original_e8']:
    d = e2unit[e2unit['scheme'] == scheme].groupby('family', as_index=False)[MC].mean()
    ref = recomp[recomp.scheme == scheme].set_index('family').sort_index()
    allok &= check(f'E2 {scheme} unit equal-weight == metrics (NaN-free cols)', fam_index(d), ref, [c for c in E2C if c != 'hours'])

report['all_ok'] = bool(allok)
(STG / 't4_stats_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
print('\nALL_OK' if allok else '\nFAILURES_PRESENT')
print('outputs:', report['outputs'])