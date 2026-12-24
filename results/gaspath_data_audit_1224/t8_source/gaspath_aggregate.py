"""Aggregate gas-path feature audit across 14 subsets + top ranking + key findings + SHA256SUMS."""
import os, glob, json, hashlib
import numpy as np, pandas as pd
OUT = '/root/autodl-tmp/gaspath_audit_features'; os.chdir(OUT)
SUBSETS = ['DS01','DS02','DS03','DS04','DS05','DS06','DS07','DS08a','DS08c','HPC','HPT','HPTLPT','LPCHPC','ALL']
sf = []; sc = []
for f in SUBSETS:
    if os.path.exists(f'{f}.channel_features.csv'): sf.append(pd.read_csv(f'{f}.channel_features.csv'))
    if os.path.exists(f'{f}.channel_combinations.csv'): sc.append(pd.read_csv(f'{f}.channel_combinations.csv'))
S = pd.concat(sf, ignore_index=True); C = pd.concat(sc, ignore_index=True)
S.to_csv('channel_features.csv', index=False); C.to_csv('channel_combinations.csv', index=False)
# top combos: high early AUC + low age confounding
C['score'] = C.early_auc_max * (1 - C.age_spearman.abs())
top = C.sort_values('score', ascending=False).groupby('dataset').head(5)
top.to_csv('top_combinations.csv', index=False)
# cross-dataset channel summary (mean over datasets)
chan = S.groupby(['channel','group']).agg(
    spearman_T_max=('spearman_T_max','mean'), spearman_hours=('spearman_hours','mean'),
    early_auc=('early_auc','mean'), snr=('snr','mean'), partial=('partial_deg_given_hours','mean')).reset_index()
chan['deg_low_age_score'] = chan.spearman_T_max * (1 - chan.spearman_hours.abs())
chan.sort_values('deg_low_age_score', ascending=False).to_csv('channel_ranking.csv', index=False)
# key findings
findings = {}
for f in SUBSETS:
    cs = C[C.dataset == f]
    if len(cs) == 0: continue
    best = cs.sort_values('score', ascending=False).iloc[0]
    cur = cs[cs.combo == 'current_W4+5resp']
    full = cs[cs.combo == 'W4+X_s+X_v32']
    findings[f] = {
        'best_combo': best.combo, 'best_early_auc_max': float(best.early_auc_max), 'best_age': float(best.age_spearman),
        'current_W4+5resp_early_auc': float(cur.early_auc_max.iloc[0]) if len(cur) else None,
        'full32_early_auc': float(full.early_auc_max.iloc[0]) if len(full) else None,
    }
json.dump(findings, open('key_findings.json','w'), indent=2)
# SHA256SUMS
def sha(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda: f.read(1<<20), b''): h.update(b)
    return h.hexdigest()
arts = sorted(f for f in os.listdir('.') if os.path.isfile(f) and f not in ('SHA256SUMS.txt','gaspath_queue.lock','gaspath_scheduler.lock'))
with open('SHA256SUMS.txt','w') as fd:
    for a in arts: fd.write(sha(a)+'  '+a+'\n')
print('AGGREGATE_DONE subsets', len(sf), 'channel_rows', len(S), 'combo_rows', len(C))
print('--- cross-dataset top deg-sensitive low-age channels ---')
print(chan.sort_values('deg_low_age_score', ascending=False).head(12).round(4).to_string(index=False))
print('--- per-dataset best combo vs current ---')
print(pd.DataFrame(findings).T.round(4).to_string())
