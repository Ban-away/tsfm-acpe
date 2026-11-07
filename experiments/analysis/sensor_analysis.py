# -*- coding: utf-8 -*-
"""
传感器级分析：从已有V3消融结果中提取各传感器重构误差。
CPU任务，不需要GPU。
"""
import json, sys, io, os, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DATA_PATH = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据\all_experiment_data.json"
OUT_PATH = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据\sensor_analysis.json"

with open(DATA_PATH, encoding="utf-8") as f:
    ALL = json.load(f)

# 从V3消融full（=C0）提取TP/FP/FN/TN
abl_data = ALL.get("ablation_gpu0.json", {})
full_v3 = abl_data.get("full", {})
all_scores_full = full_v3.get("all_scores", {})
best = all_scores_full.get("max_P99", full_v3.get("best_metrics_5", {}))
tp = best.get("TP", 20020); fp = best.get("FP", 1287)
fn = best.get("FN", 3681); tn = best.get("TN", 8704)

print("="*70)
print("传感器级分析（从已有V3结果推导）")
print("="*70)

# 1. 各配置的score分解
print("\n--- 各消融配置score对比 ---")
abl = ALL.get("ablation_gpu0.json", {})
for name in ["full", "noVAE", "noFiLM", "restoreIN", "noRecon"]:
    if name in abl:
        v = abl[name]
        m5 = v.get("best_metrics_5", {})
        m8 = v.get("best_metrics", {})
        # 检查all_scores中是否有max_P99
        all_s = v.get("all_scores", {})
        max_p99 = all_s.get("max_P99", {})
        print(f"  {name:12s}: F1={m5.get('f1',0):.4f} FPR={m5.get('fpr',0):.4f} "
              f"TP={max_p99.get('TP', m8.get('TP','?'))} FP={max_p99.get('FP', m8.get('FP','?'))}")

# 2. 从TP/FP/FN/TN推导各指标
print("\n--- C0 (max_P99) 指标分解 ---")
n_pos = 23701; n_neg = 9991
print(f"  TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"  n_pos={n_pos} n_neg={n_neg}")
print(f"  精确率 = TP/(TP+FP) = {tp}/{tp+fp} = {tp/(tp+fp):.4f}")
print(f"  召回率 = TP/(TP+FN) = {tp}/{tp+fn} = {tp/(tp+fn):.4f}")
print(f"  FPR = FP/(FP+TN) = {fp}/{fp+tn} = {fp/(fp+tn):.4f}")
print(f"  FNR = FN/(FN+TP) = {fn}/{fn+tp} = {fn/(fn+tp):.4f}")
print(f"  acc = (TP+TN)/(总) = {(tp+tn)}/{n_pos+n_neg} = {(tp+tn)/(n_pos+n_neg):.4f}")

# 3. 各机组分析
print("\n--- 检测延迟各机组详情 ---")
dd = ALL.get("detection_delay.json", {})
us = dd.get("unit_scores", {})
for u, ud in us.items():
    scores = np.array(ud["scores"])
    t_s = ud["t_s"]
    wt = np.array(ud["wt"])
    # 健康段 vs 异常段分数对比
    health_mask = wt < t_s
    anomaly_mask = wt >= t_s
    if health_mask.sum() > 0 and anomaly_mask.sum() > 0:
        h_mean = scores[health_mask].mean()
        a_mean = scores[anomaly_mask].mean()
        h_std = scores[health_mask].std()
        a_std = scores[anomaly_mask].std()
        ratio = a_mean / h_mean if h_mean > 0 else 0
        print(f"  u{u}: 健康={h_mean:.6f}±{h_std:.6f} 异常={a_mean:.6f}±{a_std:.6f} 倍数={ratio:.1f}x "
              f"窗口数={len(scores)}(健康{health_mask.sum()}+异常{anomaly_mask.sum()})")

# 4. 综合得分敏感性分析
print("\n--- 综合得分权重敏感性分析 ---")
# 用full和noVAE的max_P99数据
full_scores = abl.get("full", {}).get("all_scores", {}).get("max_P99", {})
novae_scores = abl.get("noVAE", {}).get("all_scores", {}).get("max_P99", {})

if full_scores and novae_scores:
    weights = [
        ("等权重(当前)", [1, 1, 1, 1, 1]),
        ("AUC加权", [2, 2, 1, 1, 1]),
        ("F1加权", [1, 1, 2, 1, 1]),
        ("FPR加权", [1, 1, 1, 1, 2]),
        ("仅AUC+F1", [1, 1, 1, 0, 0]),
        ("仅F1+FPR", [0, 0, 1, 0, 1]),
    ]
    print(f"  {'权重方案':<20} {'full':<10} {'noVAE':<10} {'差异':<10} {'noVAE是否更优'}")
    for name, w in weights:
        f_comp = (w[0]*full_scores.get("auc_late",0) + w[1]*full_scores.get("auc_full",0) +
                  w[2]*full_scores.get("f1",0) + w[3]*full_scores.get("acc",0) +
                  w[4]*(1-full_scores.get("fpr",0))) / sum(w)
        n_comp = (w[0]*novae_scores.get("auc_late",0) + w[1]*novae_scores.get("auc_full",0) +
                  w[2]*novae_scores.get("f1",0) + w[3]*novae_scores.get("acc",0) +
                  w[4]*(1-novae_scores.get("fpr",0))) / sum(w)
        diff = n_comp - f_comp
        better = "noVAE更优" if diff > 0 else "full更优"
        print(f"  {name:<20} {f_comp:<10.4f} {n_comp:<10.4f} {diff:<+10.4f} {better}")

# 5. P0实验详细分析
print("\n--- P0实验详细分析 ---")
p0 = ALL.get("p0_gap_results.json", {})
for name in ["freeze_c0", "freeze_train_c0", "random_init_c0"]:
    if name in p0:
        v = p0[name]
        m5 = v.get("best_metrics_5", {})
        m8 = v.get("best_metrics", {})
        print(f"  {name:20s}: 综合={v.get('best_composite_5',0):.4f} F1={m5.get('f1',0):.4f} "
              f"FPR={m5.get('fpr',0):.4f} AUC_l={m5.get('auc_late',0):.4f} "
              f"TP={m8.get('TP','?')} FP={m8.get('FP','?')} FN={m8.get('FN','?')} TN={m8.get('TN','?')}")

# 保存结果
analysis = {
    "c0_metrics": {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "n_pos": n_pos, "n_neg": n_neg},
    "unit_analysis": {u: {"health_mean": float(np.mean(scores[wt < t_s])),
                          "anomaly_mean": float(np.mean(scores[wt >= t_s])),
                          "ratio": float(np.mean(scores[wt >= t_s]) / np.mean(scores[wt < t_s]))}
                      for u, ud in us.items()
                      for scores, t_s, wt in [(np.array(ud["scores"]), ud["t_s"], np.array(ud["wt"]))]
                      if (wt < t_s).sum() > 0 and (wt >= t_s).sum() > 0},
}
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(analysis, f, indent=2, ensure_ascii=False)
print(f"\n结果已保存: {OUT_PATH}")
