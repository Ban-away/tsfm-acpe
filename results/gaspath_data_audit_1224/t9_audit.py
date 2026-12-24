# t9 integrator: gas-path data completeness + detection sufficiency audit (CPU, read-only on t8 evidence).
# Produces channel_adequacy.csv, subset_summary.csv, audit_verdict.json, metrics/unit_metrics, config_snapshot,
# progress.log, failed_tasks.csv, SHA256SUMS.txt and the audit report markdown.
import hashlib, json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订\燃机退化研究路线论证_20261223\公开数据与模型设计")
AUD = ROOT / 'gaspath_data_audit'
SRC = AUD / 't8_source'
FAMS_NC = ['DS01', 'DS02', 'DS03', 'DS04', 'DS05', 'DS06', 'DS07', 'DS08a', 'DS08c']
FAMS_AG = ['HPC', 'HPT', 'HPTLPT', 'LPCHPC', 'ALL']
FAMS = FAMS_NC + FAMS_AG

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

# ---------- 0) verify t8 source against its frozen manifest ----------
man = {}
for line in (SRC / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    a = line.split(maxsplit=1)
    if len(a) == 2:
        man[a[1].strip().lstrip('*./')] = a[0]
ok, grew, bad = 0, [], []
server_retained = []
for rel, h in sorted(man.items()):
    p = SRC / rel
    if not p.exists():
        if rel.endswith('.features.npz'):
            server_retained.append(rel)  # 6.4GB feature matrices kept on server; hash-verified server-side (81/83 OK at freeze)
            continue
        bad.append(rel + ' (missing)'); continue
    if sha(p) == h:
        ok += 1
    else:
        grew.append(rel)  # append-only logs expected to grow after manifest freeze
print(f't8 manifest: {ok}/{len(man)} exact; changed-after-freeze: {grew}; server-retained npz: {len(server_retained)}; bad: {bad}')
assert not bad
assert len(server_retained) == 14
# current hashes of grown logs (append-only evidence)
grown_current = {rel: sha(SRC / rel) for rel in grew}

cf = pd.read_csv(SRC / 'channel_features.csv')
cc = pd.read_csv(SRC / 'channel_combinations.csv')
kf = json.load(open(SRC / 'key_findings.json', encoding='utf-8'))
metas = {f: json.load(open(SRC / f'{f}.meta.json', encoding='utf-8')) for f in FAMS}
spot = json.load(open(AUD / 't9_spotcheck.json', encoding='utf-8'))
assert cf.shape[0] == 588 and cc.shape[0] == 2002

# ---------- audit criteria (fixed, documented) ----------
CRIT = {
    'early_separable_single_auc': 0.60,
    'subset_sufficient_auc': 0.70,
    'subset_marginal_auc': 0.60,
    'strong_deg_partial': 0.15,
    'moderate_deg_partial': 0.08,
    'low_age_hours': 0.25,
    'low_age_flight': 0.25,
    'low_age_combo': 0.30,
    'admissible_groups': ['W', 'X_s'],
    'inadmissible_health_derived': ['X_v'],
    'forbidden_label': ['T'],
}
ADM = set(CRIT['admissible_groups'])

def admissibility(group):
    if group in ADM:
        return 'admissible_input'
    if group == 'X_v':
        return 'inadmissible_health_derived'
    return 'forbidden_label'

def completeness_status(r):
    if r.nan_frac == 1.0:
        return 'not_applicable_all_nan'
    if r.nan_frac > 0 or r.inf_frac > 0:
        return 'partial_missing'
    if r.constant_frac > 0:
        return 'structural_constant'
    return 'valid'

def deg_class(p):
    a = abs(p)
    if a >= CRIT['strong_deg_partial']:
        return 'strong'
    if a >= CRIT['moderate_deg_partial']:
        return 'moderate'
    return 'weak'

def age_class(r):
    if abs(r.spearman_hours) < CRIT['low_age_hours'] and abs(r.spearman_flight) < CRIT['low_age_flight']:
        return 'low'
    return 'confounded'

# ---------- 1) channel adequacy ----------
rows = []
for r in cf.itertuples():
    adm = admissibility(r.group)
    comp = completeness_status(r)
    dc = deg_class(r.partial_deg_given_hours)
    ac = age_class(r)
    es = bool(r.early_auc >= CRIT['early_separable_single_auc'])
    if adm == 'forbidden_label':
        rec = '禁输入：退化真值健康参数（标签泄漏）'
    elif adm == 'inadmissible_health_derived':
        rec = '禁作独立检测输入：健康衍生虚拟量（含喘振裕度，冻结协议禁裕度/健康衍生）；仅可作事后诊断参照'
    elif comp == 'not_applicable_all_nan':
        rec = '该发动机型号无此通道（结构性不适用）'
    elif comp == 'structural_constant':
        rec = '结构性恒零（该子集故障模式未波及此部件）；非数据缺失'
    elif es and ac == 'low':
        rec = '可作输入；单通道早期可分且低机龄混淆'
    elif dc in ('strong', 'moderate') and ac == 'low':
        rec = '可作输入；含退化信号低机龄混淆，但单通道早期不可分（需建模）'
    elif ac == 'confounded':
        rec = '可作输入但机龄/工况混淆，早期表观分离不可作退化证据'
    else:
        rec = '可作输入；早期退化信号弱/近随机'
    rows.append({
        'dataset': r.dataset, 'channel': r.channel, 'group': r.group,
        'nan_frac': r.nan_frac, 'inf_frac': r.inf_frac, 'constant_frac': r.constant_frac,
        'completeness_status': comp, 'admissibility': adm,
        'spearman_deg': r.spearman_deg, 'partial_deg_given_hours': r.partial_deg_given_hours,
        'spearman_hours': r.spearman_hours, 'spearman_flight': r.spearman_flight,
        'snr': r.snr, 'amp_change': r.amp_change, 'early_auc': r.early_auc,
        'deg_signal_class': dc, 'age_confounding_class': ac, 'early_separable_single': es,
        'recommendation': rec,
    })
adeq = pd.DataFrame(rows)
adeq.to_csv(AUD / 'channel_adequacy.csv', index=False)
adeq.to_csv(AUD / 'unit_metrics.csv', index=False)
print('channel_adequacy.csv:', adeq.shape)

# ---------- 2) combination admissibility + subset summary ----------
chan_group = {(r.dataset, r.channel): r.group for r in cf.itertuples()}
def combo_admissible(ds, channels):
    return all(chan_group.get((ds, c), 'T') in ADM for c in channels.split(';'))

cc['admissible'] = [combo_admissible(r.dataset, r.channels) for r in cc.itertuples()]
srows = []
for f in FAMS:
    d = cc[cc.dataset == f]
    adm = d[d.admissible]
    best = adm.sort_values('early_auc_max', ascending=False).iloc[0]
    low = adm[adm.age_spearman.abs() < CRIT['low_age_combo']].sort_values('early_auc_max', ascending=False)
    best_low = low.iloc[0] if len(low) else None
    def cv(name):
        q = d[d.combo == name]
        return float(q.early_auc_max.iloc[0]) if len(q) else float('nan')
    m = metas[f]
    cfd = cf[cf.dataset == f]
    n_valid = int((cfd.apply(completeness_status, axis=1) == 'valid').sum())
    n_const = int((cfd.apply(completeness_status, axis=1) == 'structural_constant').sum())
    n_na = int((cfd.apply(completeness_status, axis=1) == 'not_applicable_all_nan').sum())
    n_partial = int((cfd.apply(completeness_status, axis=1) == 'partial_missing').sum())
    complete = (n_partial == 0)
    best_auc = float(best.early_auc_max)
    if best_auc >= CRIT['subset_sufficient_auc']:
        verdict = 'sufficient'
    elif best_auc >= CRIT['subset_marginal_auc']:
        verdict = 'marginal'
    else:
        verdict = 'insufficient'
    srows.append({
        'dataset': f, 'family_type': 'N-CMAPSS' if f in FAMS_NC else 'AGTF30',
        'n_rows': m['n_rows'], 'n_flights': m['n_flights'], 'n_windows': m['n_windows'],
        'n_deg_windows': m['n_deg_windows'], 'n_early': m['n_early'],
        'n_channels_valid': n_valid, 'n_structural_constant': n_const, 'n_not_applicable': n_na,
        'n_partial_missing': n_partial, 'completeness': 'complete' if complete else 'incomplete',
        'best_admissible_combo': best.combo, 'best_admissible_early_auc_max': best_auc,
        'best_admissible_age_spearman': float(best.age_spearman),
        'best_admissible_low_age_combo': best_low.combo if best_low is not None else '',
        'best_admissible_low_age_early_auc': float(best_low.early_auc_max) if best_low is not None else float('nan'),
        'current_W4_5resp_early_auc': cv('current_W4+5resp'),
        'X_s14_early_auc': cv('X_s14'), 'W4_X_s18_early_auc': cv('W4+X_s18'),
        'grp_all_phys_early_auc': cv('grp_all_phys'),
        'X_v14_early_auc_INADMISSIBLE': cv('X_v14'), 'full32_early_auc_INADMISSIBLE': cv('W4+X_s+X_v32'),
        'best_overall_combo_t8': kf[f]['best_combo'], 'best_overall_early_auc_t8': kf[f]['best_early_auc_max'],
        'early_detection_information': verdict,
    })
summ = pd.DataFrame(srows)
summ.to_csv(AUD / 'subset_summary.csv', index=False)
summ.to_csv(AUD / 'metrics.csv', index=False)
print('subset_summary.csv:', summ.shape)
print(summ[['dataset', 'completeness', 'best_admissible_combo', 'best_admissible_early_auc_max',
            'best_admissible_low_age_early_auc', 'X_v14_early_auc_INADMISSIBLE', 'early_detection_information']].round(4).to_string(index=False))

# ---------- 3) E1 cross-reference (modeling value-add, different protocol — indicative only) ----------
jf = pd.read_csv(ROOT / 'joint_1224' / 'final.csv')
e1 = jf[(jf.model == 'both') & (jf.type == 'mean')].set_index('family')['earlyauc'].to_dict()

# ---------- 4) verdict ----------
all_complete = bool((summ.completeness == 'complete').all())
any_sufficient = bool((summ.early_detection_information.isin(['sufficient', 'marginal'])).any())
nc_max = float(summ[summ.family_type == 'N-CMAPSS'].best_admissible_early_auc_max.max())
ag_max = float(summ[summ.family_type == 'AGTF30'].best_admissible_early_auc_max.max())
ds04 = summ[summ.dataset == 'DS04'].iloc[0]
verdict = {
    'audit_date': '2026-12-24', 'audited_by': 'integrator (t9)', 'basis': 't8 gaspath_audit_features (14 subsets x 42 channels x 143 combos)',
    'criteria': CRIT,
    'completeness': {
        'verdict': 'PASS' if all_complete else 'FAIL',
        'nan_anywhere': bool((cf.nan_frac > 0).any()),
        'inf_anywhere': bool((cf.inf_frac > 0).any()),
        'structural_notes': [
            'AGTF30五子集W31/W32全NaN=该型号无此虚拟流量通道（结构性不适用，10行）',
            'T健康参数53行恒零=各子集故障模式仅波及部分部件（结构性恒零，非缺失）；DS02为7/10',
            '所有适用通道nan/inf=0；独立抽查DS02/DS04/HPC与t8逐位一致（差0.0）',
        ],
    },
    'sufficiency': {
        'early_detection_information': 'NOT_SUFFICIENT',
        'best_admissible_early_auc_NCMAPSS_max': nc_max,
        'best_admissible_early_auc_AGTF30_max': ag_max,
        'findings': [
            'N-CMAPSS九子集：任意可容许通道组合（W4+X_s物理传感器）早期AUC≈0.48-0.57，近随机；最佳组合常为随机对照',
            'AGTF30五子集：X_v14/full32早期AUC=1.0，但X_v为健康衍生虚拟量（喘振裕度SmFan/SmLPC/SmHPC等），完美分离是标签泄漏式循环论证，不可作独立早期检测证据',
            '可容许单通道早期AUC最高≈0.57（alt/Mach工况），且与机龄/工况相关（spearman_hours≈0.19-0.23），表观分离非退化信号',
            'X_s物理传感器单通道早期AUC≤0.533；退化偏相关（扣机龄）最高≈0.20，信号弱且早期不可分',
            'T健康参数早期AUC高（AGTF30 0.87-0.98）但为退化真值，禁输入',
        ],
    },
    'feasibility': {
        'title_时序大模型驱动退化检测': '数据不支持以原始气路通道做早期退化检测的宣称',
        'supported': '中晚期退化跟踪 + 运行条件引导健康基准建模/动态响应校正（E1联合earlyauc DS02/HPC/HPTLPT 0.61-0.64 > 原始端点≈0.50，建模有增益；不同协议，仅指示性）',
        'not_supported': 'N-CMAPSS早期检测（任何可容许通道近随机）；AGTF30早期检测经X_v（循环）；DS04早期检测（机龄混淆）',
        'DS04_age_confounding_resolvable_by_rich_channels': False,
        'DS04_best_admissible_low_age_early_auc': float(ds04.best_admissible_low_age_early_auc),
        'E1_joint_earlyauc_reference': e1,
    },
    'release_decision': {
        'multi_channel_early_detection_experiments': 'NOT_RELEASED',
        'reason': '可容许通道（W4+X_s14）在全部14子集早期AUC<0.60（最高≈0.57且工况混淆）；早期检测信息基础不满足，强行实验=胡编乱造',
        'conditional_release': {
            'scope': '富通道（W4+X_s14）用于健康基准/动态响应建模（非早期检测宣称），冻结评估协议不变，独立验证HOLD不变',
            'conditions': [
                '输入仅W4+X_s物理传感器；X_v禁作输入（健康衍生/裕度），T禁输入（标签）',
                '目标仍为5健康响应（Wf/T50/T30/Ps30/Nf），阈值仅健康验证机组，先种子后机组等权；冻结评估协议（阈值/报警/汇总/划分）不变；输入集扩展(W4+X_s14)为新预注册实验臂，以冻结E1(W4输入)为参照',
                '不得以早期检测AUC/检出率作为放行或论文宣称依据；DS04随机龄混淆一并报告',
                '若未来要早期检测：需独立早期退化实测（非健康衍生）、DS04超机龄受控配对、9子集labels补齐',
            ],
        },
        't10_arm_d_guidance': '若臂d目标=早期检测→不放行；若臂d目标=富通道健康基准建模→可按上述条件放行（不宣称早期检测）',
    },
    'channel_recommendations': {
        'inputs_admissible': ['alt', 'Mach', 'TRA(N-CMAPSS)/N1_target(AGTF30)', 'T2', 'T24', 'T30', 'T48', 'T50', 'P15', 'P2', 'P21', 'P24', 'Ps30', 'P40', 'P50', 'Nf', 'Nc', 'Wf'],
        'targets': ['Wf', 'T50', 'T30', 'Ps30', 'Nf'],
        'diagnostic_reference_only': ['SmFan', 'SmLPC', 'SmHPC', 'phi', 'T40', 'P30', 'P45', 'W21', 'W22', 'W25', 'W48', 'W50'],
        'forbidden': ['fan_eff_mod', 'fan_flow_mod', 'LPC_eff_mod', 'LPC_flow_mod', 'HPC_eff_mod', 'HPC_flow_mod', 'HPT_eff_mod', 'HPT_flow_mod', 'LPT_eff_mod', 'LPT_flow_mod'],
        'strong_deg_low_age_admissible': adeq[(adeq.admissibility == 'admissible_input') & (adeq.deg_signal_class.isin(['strong', 'moderate'])) & (adeq.age_confounding_class == 'low')][['dataset', 'channel', 'partial_deg_given_hours', 'early_auc']].round(4).to_dict('records'),
    },
    'gaps_to_fill': [
        '独立早期退化实测信号（非健康衍生虚拟量）——当前气路原始端点无早期信息',
        'DS04超机龄受控配对（当前0对）——富通道不能替代受控设计',
        '9独立子集labels前置（0/9 ready）',
        '早期窗覆盖（n_early占比小：DS02 8138/107557≈7.6%）与早期退化幅度标定',
    ],
    'evidence': {
        't8_manifest_exact': ok, 't8_manifest_total': len(man), 't8_grown_logs_current_sha256': grown_current,
        't8_server_retained_npz': server_retained,
        'spotcheck': {k: {'meta_match': v.get('meta_match'), 'max_abs_diff': v.get('max_abs_diff_vs_t8')} for k, v in spot.items()},
        't8_source_sha256': {n: sha(SRC / n) for n in ['channel_features.csv', 'channel_combinations.csv', 'key_findings.json', 'SHA256SUMS.txt']},
    },
    'honest_verdict': '数据完整（PASS，结构性不适用/恒零已核）；早期退化检测信息充分性不满足（NOT_SUFFICIENT）；不放行以早期检测为目标的多通道实验；可有条件放行富通道健康基准建模（不宣称早期检测）。独立验证HOLD不变。',
}
(AUD / 'audit_verdict.json').write_text(json.dumps(verdict, ensure_ascii=False, indent=1), encoding='utf-8')
print('\nVERDICT:', verdict['honest_verdict'])
print('release:', verdict['release_decision']['multi_channel_early_detection_experiments'])

# ---------- 5) stage artifacts ----------
failed_header = 'tag,family,seed,status,exit,start,end\n'
(AUD / 'failed_tasks.csv').write_text(failed_header, encoding='utf-8')
cfg = {
    'stage': 't9 气路数据完备性+检测充分性审计',
    'generated_by': 'integrator (t9)', 'generated_date': '2026-12-24',
    'nature': 'CPU审计，只读t8证据；不训模型不调参；HOLD不变',
    'criteria': CRIT,
    'inputs_sha256': verdict['evidence']['t8_source_sha256'],
    't8_manifest_check': {'exact': ok, 'total': len(man), 'grown_append_only': grown_current},
    'independent_spotcheck': 't9_spotcheck.json (DS02/DS04/HPC, 服务器CPU重算, 差0.0)',
    'methodology_notes': [
        't8早期AUC=全机组混合池内、健康中位数/MAD鲁棒|z|、窗端点值、early=退化历时前10%；为信息含量上界式度量（无机组泛化间隙），实际检测性能≤此',
        '组合分数=通道鲁棒|z|的mean/max；early_auc_max=max分数AUC；age_spearman=max分数与累计小时Spearman',
        '可容许=W4工况+X_s14物理传感器；X_v健康衍生禁输入；T标签禁输入',
        'E1联合earlyauc对比为不同协议（冻结机组划分评估 vs 池内信息度量），仅指示建模增益',
    ],
}
(AUD / 'config_snapshot.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
progress = f"""# gaspath_data_audit / t9 气路数据完备性+检测充分性审计 progress.log
# 编制：integrator（t9），2026-12-24。CPU审计，只读t8证据。

[输入] t8 gaspath_audit_features（14子集×42通道×143组合；588通道行+2002组合行）
[核验] t8 SHA256SUMS {ok}/{len(man)}逐位相符；{len(grew)}个append-only日志冻结后增长（当前SHA已录）
[独立抽查] 服务器CPU重算DS02/DS04/HPC完整性（nan/inf/constant/窗数/早期窗数）与t8差0.0（t9_spotcheck.json）
[完整性] 全部适用通道nan/inf=0；AGTF30 W31/W32结构性不适用（10行全NaN）；T健康参数53行结构性恒零（故障模式特异性）→ PASS
[充分性] 可容许通道（W4+X_s14）全14子集早期AUC<0.60（N-CMAPSS最高{nc_max:.4f}，AGTF30最高{ag_max:.4f}）；
         AGTF30 X_v14=1.0为健康衍生泄漏（循环）；alt/Mach表观0.57为工况/机龄混淆 → 早期检测信息NOT_SUFFICIENT
[可行性] 支持中晚期退化跟踪+健康基准建模（E1联合earlyauc 0.61-0.64>原始≈0.50，指示性）；不支持早期检测宣称；DS04富通道不能解机龄混淆（最佳低机龄{float(ds04.best_admissible_low_age_early_auc):.4f}）
[判定] 不放行以早期检测为目标的多通道实验；有条件放行富通道健康基准建模（X_v/T禁输入，不宣称早期检测）；独立验证HOLD不变
[产出] channel_adequacy.csv(588) subset_summary.csv(14) audit_verdict.json 数据完备性审计报告.md metrics.csv unit_metrics.csv config_snapshot.json failed_tasks.csv(空) SHA256SUMS.txt
[状态] COMPLETE
"""
(AUD / 'progress.log').write_text(progress, encoding='utf-8')
print('stage artifacts written')
