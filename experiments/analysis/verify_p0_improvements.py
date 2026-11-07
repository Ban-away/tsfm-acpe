# -*- coding: utf-8 -*-
"""
P0改进验证（CPU，用已有npz数据）：
1. 机组自适应校准（域偏移修正）
2. EWMA漂移检测（早期退化）
3. 组合信号
全部threshold-free用AUC评估 + 干净协议下算composite
"""
import numpy as np, os, sys, io, json
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DATA = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据"
d = np.load(os.path.join(DATA, "sq_analysis_data.npz"), allow_pickle=True)

test_scores = d['test_scores_max']      # (n_test,)
test_y = d['test_y']                    # (n_test,) bool
test_yl = d['test_yl']                  # (n_test,) bool
test_units = d['test_units']            # (n_test,)
val_scores = d['val_scores_max']        # (n_val,)

units = np.unique(test_units)
print(f"测试机组: {units}, 总窗口: {len(test_scores)}")
print(f"验证窗口: {len(val_scores)} (全健康)")

# 每机组健康/异常分布
for u in units:
    m = test_units == u
    n_h = np.sum(~test_y[m]); n_a = np.sum(test_y[m])
    print(f"  u{u}: 健康{n_h} 异常{n_a} (健康占{n_h/m.sum()*100:.0f}%)")

def auc_report(name, scores):
    al = roc_auc_score(test_yl, scores)
    af = roc_auc_score(test_y, scores)
    return name, al, af

results = []

# ============ 信号1: 基准 (原始max score) ============
results.append(auc_report("基准max", test_scores))

# ============ 信号2: 机组自适应校准 (z-score per unit, 前20%为calib) ============
calib_frac = 0.20
unit_z = np.zeros_like(test_scores, dtype=float)
for u in units:
    idx = np.where(test_units == u)[0]
    n_cal = max(10, int(len(idx) * calib_frac))
    cal = test_scores[idx[:n_cal]]            # 前20%假设健康
    mu, sg = cal.mean(), cal.std() + 1e-8
    unit_z[idx] = (test_scores[idx] - mu) / sg
results.append(auc_report("机组校准z", unit_z))

# 机组校准(robust: median/MAD)
unit_zr = np.zeros_like(test_scores, dtype=float)
for u in units:
    idx = np.where(test_units == u)[0]
    n_cal = max(10, int(len(idx) * calib_frac))
    cal = test_scores[idx[:n_cal]]
    med = np.median(cal)
    mad = np.median(np.abs(cal - med)) * 1.4826 + 1e-8
    unit_zr[idx] = (test_scores[idx] - med) / mad
results.append(auc_report("机组校准robust", unit_zr))

# ============ 信号3: EWMA漂移检测 ============
def ewma_drift(scores_per_unit, alpha):
    """drift = score - slow_EWMA baseline (正=高于近期基线)"""
    out = np.zeros_like(scores_per_unit, dtype=float)
    b = scores_per_unit[0]
    for t in range(len(scores_per_unit)):
        b = alpha * scores_per_unit[t] + (1 - alpha) * b
        out[t] = scores_per_unit[t] - b
    return out

for alpha in [0.02, 0.05, 0.1]:
    drift = np.zeros_like(test_scores, dtype=float)
    for u in units:
        idx = np.where(test_units == u)[0]
        drift[idx] = ewma_drift(test_scores[idx], alpha)
    results.append(auc_report(f"EWMA漂移(a={alpha})", drift))

# ============ 信号4: 组合 (机组校准z + EWMA漂移标准化) ============
# 标准化drift per unit
drift = np.zeros_like(test_scores, dtype=float)
for u in units:
    idx = np.where(test_units == u)[0]
    dr = ewma_drift(test_scores[idx], 0.05)
    drift[idx] = dr
# per-unit标准化drift
drift_z = np.zeros_like(drift)
for u in units:
    idx = np.where(test_units == u)[0]
    n_cal = max(10, int(len(idx) * calib_frac))
    mu, sg = drift[idx[:n_cal]].mean(), drift[idx[:n_cal]].std() + 1e-8
    drift_z[idx] = (drift[idx] - mu) / sg

for w in [0.3, 0.5, 0.7]:
    combo = (1 - w) * unit_z + w * drift_z
    results.append(auc_report(f"组合z+drift(w={w})", combo))

# ============ 输出AUC对比 ============
print(f"\n{'='*70}")
print(f"信号质量对比 (threshold-free AUC)")
print(f"{'='*70}")
print(f"{'信号':<22} {'AUC_late':<10} {'AUC_full':<10} {'full提升':<10}")
print("-"*55)
base_af = results[0][2]
for name, al, af in results:
    print(f"{name:<22} {al:<10.4f} {af:<10.4f} {af-base_af:<+10.4f}")

# ============ composite对比 (干净协议: 机组校准z vs 基准) ============
print(f"\n{'='*70}")
print(f"Composite对比 (验证集P99阈值协议)")
print(f"{'='*70}")

def composite(scores_test, scores_val, y, yl, pct=99):
    # 验证集标准化(全局z) → 阈值; 测试集per-unit标准化 → 应用
    val_z = (scores_val - scores_val.mean()) / (scores_val.std() + 1e-8)
    thr = np.percentile(val_z, pct)
    pred = scores_test > thr
    TP=int(np.sum(pred&y));FP=int(np.sum(pred&~y))
    FN=int(np.sum(~pred&y));TN=int(np.sum(~pred&~y))
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;acc=(TP+TN)/(TP+FP+FN+TN)
    al=roc_auc_score(yl,scores_test);af=roc_auc_score(y,scores_test)
    comp=(al+af+f1+acc+(1-fpr))/5
    return comp, f1, fpr, acc, al, af

# 基准: 验证集原始分数P99 → 测试原始分数
comp_b, f1_b, fpr_b, acc_b, al_b, af_b = composite(test_scores, val_scores, test_y, test_yl)
print(f"基准(max_P99):      综合={comp_b:.4f} F1={f1_b:.4f} FPR={fpr_b:.4f} AUC_f={af_b:.4f}")

# 机组校准z: 验证集全局z的P99 → 测试per-unit z
comp_z, f1_z, fpr_z, acc_z, al_z, af_z = composite(unit_z, val_scores, test_y, test_yl)
print(f"机组校准z(P99):     综合={comp_z:.4f} F1={f1_z:.4f} FPR={fpr_z:.4f} AUC_f={af_z:.4f}")
print(f"  → FPR变化: {fpr_b:.4f} → {fpr_z:.4f} ({(fpr_z-fpr_b)*100:+.1f}%)")
print(f"  → 综合变化: {comp_b:.4f} → {comp_z:.4f} ({comp_z-comp_b:+.4f})")

# 组合信号
comp_c, f1_c, fpr_c, acc_c, al_c, af_c = composite(0.5*unit_z+0.5*drift_z, val_scores, test_y, test_yl)
print(f"组合z+drift(P99):   综合={comp_c:.4f} F1={f1_c:.4f} FPR={fpr_c:.4f} AUC_f={af_c:.4f}")

print(f"\n{'='*70}")
print(f"结论")
print(f"{'='*70}")
best = max(results, key=lambda r: r[2])
print(f"AUC_full最优信号: {best[0]} ({best[2]:.4f}, 基准{base_af:.4f}, 提升{best[2]-base_af:+.4f})")
print(f"机组校准FPR: {fpr_b:.4f}→{fpr_z:.4f} ({'有效降FPR' if fpr_z<fpr_b else '未降FPR'})")
