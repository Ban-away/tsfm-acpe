# -*- coding: utf-8 -*-
"""
T5: FD00x工况跳变率 ↔ 逐机组检测失效 秩相关 (文档2 §4-T5)
假设: 机组失败(逐机组AUC低)与其工况跳变率正相关; 第二候选=机组寿命长度
数据: f2c G1_mean 5种子JSON的per_unit_auc + train_FD00x.txt逐循环工况格
口径: cond_key_round=(0,2,0)冻结; 跳变率=相邻循环格变化次数/(n-1)
判定(预注册): |ρ|≥0.4且p<0.05且跨种子方向一致→跳变率作分层变量; 否则写"机组级随机效应"
"""
import json, sys, glob
import numpy as np
import pandas as pd
from scipy import stats as st
sys.stdout.reconfigure(encoding='utf-8')

OUT = '/root/autodl-tmp/logs_results'

def cell_key(op_row):
    return (round(float(op_row[0]), 0), round(float(op_row[1]), 2), round(float(op_row[2]), 0))

def load_fd(fd_num):
    fp = f'/root/autodl-tmp/data/C-MAPSS/train_FD00{fd_num}.txt'
    rows = []
    with open(fp) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 26:
                rows.append([int(parts[0])] + [float(x) for x in parts[2:5]])
    df = pd.DataFrame(rows)
    return df

results = {}
for ds in ['fd002', 'fd004']:
    fd_num = int(ds[-1])
    df = load_fd(fd_num)
    eng_col, op_cols = df.columns[0], list(df.columns[1:4])

    # 逐机组跳变率+寿命
    unit_info = {}
    for eng in df[eng_col].unique():
        g = df[df[eng_col] == eng]
        ops = g[op_cols].values
        keys = [cell_key(r) for r in ops]
        jumps = sum(1 for i in range(1, len(keys)) if keys[i] != keys[i - 1])
        unit_info[int(eng)] = dict(n_cycles=len(g), jump_rate=jumps / max(1, len(keys) - 1),
                                   n_cells=len(set(keys)))

    # 逐机组AUC (f2c G1 5种子)
    per_seed = {}
    for s in [42, 123, 456, 789, 2024]:
        d = json.load(open(f'{OUT}/f2c_G1_mean_{ds}_s{s}.json'))
        per_seed[s] = d['per_unit_auc']  # {unit: auc}

    # 汇总: 种子均值AUC per unit + 各种子ρ
    units = sorted(per_seed[42].keys(), key=int)
    rhos, ps = [], []
    per_unit_rows = []
    for s in [42, 123, 456, 789, 2024]:
        u_list, a_list, j_list, n_list = [], [], [], []
        for u in units:
            auc = per_seed[s][u]
            if np.isnan(auc):
                continue
            ui = unit_info[int(u)]
            u_list.append(int(u)); a_list.append(auc)
            j_list.append(ui['jump_rate']); n_list.append(ui['n_cycles'])
        rho, p = st.spearmanr(j_list, a_list)
        rho_n, p_n = st.spearmanr(n_list, a_list)
        rhos.append(rho); ps.append(p)
        if s == 42:
            per_unit_rows = [dict(unit=u, auc=round(a, 4), jump_rate=round(j, 4), n_cycles=nc)
                             for u, a, j, nc in zip(u_list, a_list, j_list, n_list)]
            rho_len, p_len = rho_n, p_n
            n_units = len(u_list)
            fails = [u for u, a in zip(u_list, a_list) if a < 0.5]
            fail_jr = [j for u, a, j in zip(u_list, a_list, j_list) if a < 0.5]
            ok_jr = [j for u, a, j in zip(u_list, a_list, j_list) if a >= 0.5]

    mean_rho = float(np.mean(rhos))
    dir_consistent = all((r > 0) == (rhos[0] > 0) for r in rhos)
    verdict = ('换用跳变率作分层变量(|ρ|≥0.4且p<0.05且方向一致)' if abs(mean_rho) >= 0.4 and max(ps) < 0.05 and dir_consistent
               else '机组异质性无法用工况跳变率解释→归因机组级随机效应, 限制节如实陈述')
    results[ds] = dict(
        n_test_units=n_units, n_fail_units=len(fails),
        spearman_jump_vs_auc={'mean_rho': round(mean_rho, 4), 'per_seed_rho': [round(r, 4) for r in rhos],
                              'per_seed_p': [round(p, 4) for p in ps], 'direction_consistent': bool(dir_consistent)},
        spearman_length_vs_auc={'rho': round(float(rho_len), 4), 'p': round(float(p_len), 4)},
        fail_units_jump_rate_mean=round(float(np.mean(fail_jr)) if fail_jr else None, 4),
        ok_units_jump_rate_mean=round(float(np.mean(ok_jr)) if ok_jr else None, 4),
        verdict=verdict,
        per_unit=per_unit_rows[:60],
    )
    print(f'{ds}: n={n_units}, 失效机组(ACP<0.5)={len(fails)}, '
          f'跳变率ρ均值={mean_rho:.3f} (种子ρ={np.round(rhos, 3)}), '
          f'长度ρ={rho_len:.3f}(p={p_len:.4f}), 失效组跳变率={np.mean(fail_jr) if fail_jr else float("nan"):.4f} '
          f'vs 正常组={np.mean(ok_jr):.4f}')
    print(f'  判定: {verdict}')

json.dump({'experiment': 'T5: FD00x工况跳变率↔逐机组AUC秩相关',
           'protocol': 'cond_key_round=(0,2,0); 跳变率=相邻循环格变化/(n-1); AUC=f2c G1 5种子',
           'results': results},
          open('/root/autodl-tmp/logs_results/t5_jump_corr.json', 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False)
print('\n已存: t5_jump_corr.json')
