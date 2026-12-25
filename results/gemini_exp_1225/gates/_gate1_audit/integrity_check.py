"""integrity_check.py — 诚信专项核查（captain指令②⑤）：覆盖完整性/cherry-pick/冻结划分/阈值出处/阴性保留。CPU-only。"""
import glob, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path('/root/autodl-tmp/gemini_exp_1225')
AUD = OUT / '_gate1_audit'
FAMS = ['DS02', 'DS04', 'HPC', 'HPTLPT']
SEEDS = [42, 123, 789]
FROZEN = {
    'DS02': {'train': [2, 5, 10, 16], 'val': [18], 'test': [11, 14, 15, 20]},
    'DS04': {'train': [1, 2, 3, 4, 5], 'val': [6], 'test': [7, 8, 9, 10]},
    'HPC': {'train': [12,15,17,18,19,21,23,25,26,27,28,29,31,32,33,34,36,37,38,39,42,43,44,46,47,49,50,51,52,54,56,58,59],
            'val': [2,3,4,5,6,7,8,9,13], 'test': [1,10,11,14,16,20,22,24,30,35,40,41,45,48,53,55,57,60]},
    'HPTLPT': {'train': [17,19,20,22,24,26,27,28,31,32,33,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,57,58],
               'val': [5,6,7,8,13,14,15,16,18], 'test': [1,2,3,4,9,10,11,12,21,23,25,29,30,34,55,56,59,60]},
}
EXP = {'e0': ('e0_baselines', None), 'e1': ('e1_attention_physics', 7),
       'e2': ('e2_slow_fast', 6), 'e4': ('e4_hetero_trend', 4)}
rep = {}

# 1. 覆盖完整性（全因子，无缺格=无挑跑）+ 阴性保留
for exp, (dname, narms) in EXP.items():
    d = OUT / dname
    files = [Path(f).name[:-len('.unit.csv')] for f in glob.glob(str(d / '*_s*.unit.csv'))]
    cells = {}
    for tag in files:
        fam, rest = tag.split('.', 1)
        method, s = rest.rsplit('_s', 1)
        cells.setdefault(fam, {}).setdefault(method, []).append(int(s))
    missing = []
    if narms:
        for fam in FAMS:
            if len(cells.get(fam, {})) != narms:
                missing.append(f'{fam}: arms={len(cells.get(fam, {}))} expect={narms}')
            for m, ss in cells.get(fam, {}).items():
                if sorted(ss) != SEEDS:
                    missing.append(f'{fam}.{m}: seeds={sorted(ss)} expect={SEEDS}')
    # failed_tasks 行数（不删行核查）
    ft = list(glob.glob(str(d / 'failed_tasks*.csv')))
    ft_rows = {}
    for f in ft:
        df = pd.read_csv(f)
        ft_rows[Path(f).name] = int(len(df))
    rep[exp] = dict(n_runs=len(files), n_methods_per_fam={f: len(cells.get(f, {})) for f in FAMS},
                    coverage_missing=missing, failed_tasks_files=ft_rows)

# 2. 冻结划分 + 训验全健康 + 机组互斥（独立从 meta 重核）
split_rep = {}
for fam in FAMS:
    m = np.load(OUT / 'prepared' / fam / 'meta.npz', allow_pickle=True)
    info = m['info'].astype(np.float64)
    tr, va, te = m['tr_idx'], m['va_idx'], m['te_idx']
    ut = sorted(int(u) for u in np.unique(info[tr, 1]))
    uv = sorted(int(u) for u in np.unique(info[va, 1]))
    ue = sorted(int(u) for u in np.unique(info[te, 1]))
    f = FROZEN[fam]
    split_rep[fam] = dict(
        train_match=ut == sorted(f['train']), val_match=uv == sorted(f['val']), test_match=ue == sorted(f['test']),
        train_all_healthy=bool((info[tr, 3] == 1).all()), val_all_healthy=bool((info[va, 3] == 1).all()),
        units_disjoint=bool(set(ut).isdisjoint(set(uv) | set(ue)) and set(uv).isdisjoint(set(ue))),
        n_train=len(tr), n_val=len(va), n_test=len(te),
        test_units=ue)
rep['frozen_splits'] = split_rep

# 3. 协议常量（prepared summary vs schema 设计口径）+ 阈值仅 val 出处
proto = {}
for fam in FAMS:
    sj = json.load(open(OUT / 'prepared' / fam / 'summary.json'))
    proto[fam] = {k: sj.get(k) for k in ('context_length', 'decision_stride', 'first_end_offset', 'stride', 'context') if k in sj}
    proto[fam + '_keys'] = list(sj.keys())
rep['protocol_summary'] = proto

# 4. 阈值出处：抽查每实验每子集1跑，存档thr == 仅健康val P99（higher），且 != test分位（证非test调阈）
thr_rep = []
for exp, (dname, _) in EXP.items():
    d = OUT / dname
    for fam in FAMS:
        fs = sorted(glob.glob(str(d / f'{fam}.*_s42.unit.csv')))
        if not fs:
            continue
        p = Path(fs[0]); tag = p.name[:-len('.unit.csv')]
        res = np.load(d / f'{tag}.res.npy')
        sbp = d / f'{tag}.scale_b.npy'
        sb = np.load(sbp) if sbp.exists() else None
        m = np.load(OUT / 'prepared' / fam / 'meta.npz', allow_pickle=True)
        ev = np.r_[m['va_idx'], m['te_idx']]
        info = m['info'].astype(np.float64)[ev]
        e = res.astype(np.float64)
        if sb is not None:
            e = e / np.maximum(sb.astype(np.float64), 1e-4)
        va = info[:, 0] == 1; te = info[:, 0] == 2
        med = np.median(e[va], axis=0)
        a = e - med
        mad = np.maximum(np.median(np.abs(a[va]), axis=0), 1e-7)
        sc = np.abs(a / mad).max(axis=1)
        thr_val = float(np.quantile(sc[va], 0.99, method='higher'))
        thr_test = float(np.quantile(sc[te], 0.99, method='higher'))
        ref = pd.read_csv(p)
        thr_arch = float(ref['thr'].iloc[0])
        thr_rep.append(dict(exp=exp, run=tag, thr_archived=thr_arch, thr_val_P99=thr_val,
                            thr_test_P99=thr_test, matches_val=bool(np.isclose(thr_arch, thr_val, rtol=1e-9)),
                            differs_from_test=bool(not np.isclose(thr_val, thr_test, rtol=1e-6))))
rep['threshold_provenance'] = thr_rep

# 5. 阴性结果保留：确认不利臂仍在汇总（A5/B5 AGTF30/c2负增益）
neg = {}
e1 = pd.read_csv(OUT / 'e1_attention_physics/e1_summary.csv')
neg['A5_present_all_fams'] = sorted(e1[e1.method == 'A5_full_phys'].family.unique().tolist())
e2 = pd.read_csv(OUT / 'e2_slow_fast/e2_summary.csv')
neg['B5_present_all_fams'] = sorted(e2[e2.method == 'B5_flagship_BAD_chronos2'].family.unique().tolist())
e0 = pd.read_csv(OUT / 'e0_baselines/e0_summary.csv')
neg['c2_present_all_fams'] = sorted(e0[e0.method == 'c2'].family.unique().tolist())
neg['e0_methods'] = sorted(e0.method.unique().tolist())
rep['negative_retention'] = neg

json.dump(rep, open(AUD / 'integrity_check.json', 'w'), indent=2, ensure_ascii=False, default=str)
print('COVERAGE_MISSING:', {e: rep[e]['coverage_missing'] for e in EXP})
print('FAILED_TASKS:', {e: rep[e]['failed_tasks_files'] for e in EXP})
print('SPLITS_ALL_MATCH:', all(all(v[k] for k in ('train_match','val_match','test_match','train_all_healthy','val_all_healthy','units_disjoint')) for v in split_rep.values()))
print('THR_MATCHES_VAL:', all(t['matches_val'] for t in thr_rep), 'DIFFERS_TEST:', all(t['differs_from_test'] for t in thr_rep))
print('NEG_RETENTION:', neg['A5_present_all_fams'], neg['B5_present_all_fams'], neg['c2_present_all_fams'])
print('INTEGRITY_CHECK_DONE')