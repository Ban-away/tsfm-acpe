# t6 路径A固定协议检测补充分析（应用探索，CPU，不调参不重训）。
# - joint both：复用 joint_1224 既有残差，measures.score 原样（P99-higher 健康验证阈值 +
#   连续三次同航班越限 + 航班边界清零 + 6000点/百小时），逐机组重算并与 final_unit.csv 核对。
# - time-only 负对照：累计运行小时作为分数，套用同一 measures.score 规则（无任何调参）。
# - 机龄混淆：从 age_1224/age_control.csv 复核早期扣时间项相关中位数；从 drift_units.csv 复核
#   hours/cycle 对照（探索性航班级协议，单独标注）。
# 严禁：调阈值/平滑系数/机龄校正/重训/独立子集。本脚本只读既有归档，输出到新目录。
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent          # detection_appexplor_1224
ROOT = HERE.parent                               # 公开数据与模型设计
J = ROOT / 'joint_1224'
os.chdir(J)                                      # measures 相对路径（../dyn_1360226 等）
sys.path.insert(0, str(J))
import measures as M

FAMS = ['DS02', 'DS04']
SEEDS = [42, 123, 789]
COLS = 'family tag unit err dynerr lowerr nearerr auc dynauc earlyauc fpr dynfpr early_tpr alarms fp100 earlyhit by10 by20 hit hours thr healthy_n'.split()

def rows_to_df(rows, model, seed):
    df = pd.DataFrame(rows, columns=COLS)
    df = df.rename(columns={'tag': 'model'})
    df['model'] = model
    df['seed'] = seed
    df['clean10'] = df['by10'] * (df['alarms'] == 0)
    df['clean20'] = df['by20'] * (df['alarms'] == 0)
    return df

def time_hours(f, parts):
    # 累计运行小时（机组寿命内逐航班累加 + 窗末端偏移），仅用既有航班清单与 meta，无新拟合。
    u, va, te, dyn, y, secs = parts
    lab = json.load(open(M.labels / (f + '.json')))
    lengths = {(i, c): n for part, sp, i, c, b, n, hs, ph, el in lab}
    hours = np.zeros(len(u))
    for j in np.unique(u[:, 1]):
        g = np.flatnonzero(u[:, 1] == j)
        order = g[np.argsort(u[g, 2])]            # 按航班号排序（windows() 已断言 cycle 单调）
        cum = 0.0
        for i in order:
            c = int(u[i, 2])
            hours[i] = (cum + u[i, 5] + 1) / 3600.0
            cum += lengths[(j, c)]
    return hours

all_rows = []
check_fail = []
for f in FAMS:
    parts = M.data(f)
    close = np.load(ROOT / 'verify_4330039' / (f + '.range.npz'))['strength'] == 0
    # joint both：三种子 + 残差集平均（ensemble，单独标注）
    es = []
    for seed in SEEDS:
        e = np.load(J / (f + '.both_' + str(seed) + '.npy'))
        assert np.isfinite(e).all()
        es.append(e)
        all_rows.append(rows_to_df(list(M.score(f, 'both', e, parts, close)), 'both', seed))
    all_rows.append(rows_to_df(list(M.score(f, 'both', np.mean(es, 0), parts, close)), 'both', 0))
    # time-only 负对照：同一 measures.score 规则，分数=累计运行小时（单通道）
    h = time_hours(f, parts)
    assert np.isfinite(h).all()
    all_rows.append(rows_to_df(list(M.score(f, 'timeonly', h[:, None], parts, close)), 'timeonly', -1))

det = pd.concat(all_rows, ignore_index=True)
det = det[['family', 'model', 'seed', 'unit'] + [c for c in COLS if c not in ('family', 'tag', 'unit')] + ['clean10', 'clean20']]
det.to_csv(HERE / 'detection_units.csv', index=False)

# 与 t1 已验证的 final_unit.csv 逐行核对（both，三种子+ensemble）
fu = pd.read_csv(J / 'final_unit.csv')
fu = fu[(fu.model == 'both') & (fu.family.isin(FAMS))].copy()
mine = det[det.model == 'both'].copy()
key = ['family', 'seed', 'unit']
a = mine.set_index(key).sort_index()
b = fu.set_index(key).sort_index()
num = [c for c in a.columns if c not in ('model',) and pd.api.types.is_numeric_dtype(a[c])]
pd.testing.assert_frame_equal(a[num], b[num], rtol=1e-6, atol=1e-8, check_dtype=False)
print('PASS both per-unit rows == final_unit.csv (rtol 1e-6), rows =', len(a))

# 逐机组汇总：先种子等权（42/123/789），ensemble 与 timeonly 单列
def summarize(df):
    g = df.groupby(['family', 'model', 'unit'], as_index=False).agg(
        fp100=('fp100', 'mean'), alarms=('alarms', 'mean'),
        by10=('by10', 'mean'), by20=('by20', 'mean'),
        clean10=('clean10', 'mean'), clean20=('clean20', 'mean'),
        earlyauc=('earlyauc', 'mean'), auc=('auc', 'mean'), hit=('hit', 'mean'),
        hours_mean=('hours', 'mean'), hours_n=('hours', 'count'), thr=('thr', 'mean'))
    return g
real = det[(det.model == 'both') & (det.seed.isin(SEEDS))]
ens = det[(det.model == 'both') & (det.seed == 0)].copy()
tim = det[det.model == 'timeonly'].copy()
summ = pd.concat([summarize(real), summarize(ens), summarize(tim)], ignore_index=True)
summ.to_csv(HERE / 'detection_units_summary.csv', index=False)
print('\n逐机组汇总（both=三种子等权；both_ens=残差集平均；timeonly=累计小时负对照，同一固定规则）:')
print(summ.round(4).to_string(index=False))

# 负对照判别力对比：模型 vs 时间（逐机组 + 族均值）
cmp_rows = []
for f in FAMS:
    for j in sorted(real[real.family == f].unit.unique()):
        m = summ[(summ.family == f) & (summ.model == 'both') & (summ.unit == j)].iloc[0]
        t = summ[(summ.family == f) & (summ.model == 'timeonly') & (summ.unit == j)].iloc[0]
        cmp_rows.append({'family': f, 'unit': int(j),
                         'model_earlyauc': m.earlyauc, 'time_earlyauc': t.earlyauc,
                         'model_auc': m.auc, 'time_auc': t.auc,
                         'model_by10': m.by10, 'time_by10': t.by10,
                         'model_clean10': m.clean10, 'time_clean10': t.clean10,
                         'model_fp100': m.fp100, 'time_fp100': t.fp100,
                         'model_hours': m.hours_mean, 'time_hours': t.hours_mean})
cmp = pd.DataFrame(cmp_rows)
fam = cmp.groupby('family').mean(numeric_only=True).reset_index()
cmp_out = pd.concat([cmp, fam.assign(unit=-1)], ignore_index=True)
cmp_out.to_csv(HERE / 'negative_control.csv', index=False)
print('\n模型 vs 累计时间 判别力对比（unit=-1 为族均值）:')
print(cmp_out.round(4).to_string(index=False))

# 机龄混淆复核（既有 age_1224 诊断，只读复核，不重算 GPU 部分）
ac = pd.read_csv(ROOT / 'age_1224' / 'age_control.csv')
q = ac[(ac.variant == 'end') & (ac.score == 'median') & (ac.stage == 'early')]
age_med = q.groupby(['family', 'model'])[['raw', 'adjusted', 'diff']].median().round(4).reset_index()
age_med.to_csv(HERE / 'age_confounding_check.csv', index=False)
print('\nage_control 早期扣时间项相关中位数（variant=end, score=median）:')
print(age_med.to_string(index=False))
du = pd.read_csv(J / 'drift_units.csv')
d0 = du[(du.drop_id == 0) & (du.model.isin(['hours', 'cycle', 'both']))]
dg = d0.groupby(['family', 'model'])[['alarms', 'fp100', 'by10', 'by20', 'clean10', 'clean20', 'hit', 'auc10']].mean().round(4).reset_index()
dg.to_csv(HERE / 'drift_time_control_check.csv', index=False)
print('\ndrift 探索性航班级协议 hours/cycle 对照复核（drop_id=0）:')
print(dg.to_string(index=False))

# 门控判定（预注册：age protocol.md + t3 决策文件）
ds02_clean10 = float(summ[(summ.family == 'DS02') & (summ.model == 'both')].clean10.mean())
ds04_time_by10 = float(dg[(dg.family == 'DS04') & (dg.model == 'hours')].by10.iloc[0])
ds04_adj_joint = float(age_med[(age_med.family == 'DS04') & (age_med.model == 'joint')].adjusted.iloc[0])
ds04_adj_ext = float(age_med[(age_med.family == 'DS04') & (age_med.model == 'external')].adjusted.iloc[0])
gate = {
    'protocol': 'frozen point-level (measures.score verbatim): P99-higher healthy-val + 3-consecutive same-flight + flight reset + 6000/100h',
    'arm': 'joint_1224 both (fixed residuals, no retrain, no tuning)',
    'positioning': 'application exploration (NOT a main contribution)',
    'DS02_clean10_family_mean': ds02_clean10,
    'DS02_gate_clean10_gt0': ds02_clean10 > 0,
    'DS04_timeonly_by10_drift_hours': ds04_time_by10,
    'DS04_early_adjusted_corr_joint': ds04_adj_joint,
    'DS04_early_adjusted_corr_external': ds04_adj_ext,
    'DS04_age_confounding_resolved': bool(ds04_adj_joint > 0 and ds04_adj_ext > 0),
    'gate_passed': bool(ds02_clean10 > 0 and ds04_adj_joint > 0 and ds04_adj_ext > 0),
    'decision': 'STOP early-detection optimization; demote to case study + limitations discussion' if not (ds02_clean10 > 0 and ds04_adj_joint > 0 and ds04_adj_ext > 0) else 'gate passed',
    'no_tuning_declaration': '未调阈值/平滑系数/机龄校正；未重训；未启动独立子集；time-only 对照套用同一固定规则',
}
(HERE / 'gate_evaluation.json').write_text(json.dumps(gate, ensure_ascii=False, indent=1), encoding='utf-8')
print('\n门控判定:', json.dumps(gate, ensure_ascii=False))
print('\nDONE')