# -*- coding: utf-8 -*-
"""verify0_e5_switch_density_grad.py — E5 残差混杂定量：混合窗内切换密度 → 分数/FPR 梯度【零算力】

背景
----
E5（MetroPT-2022）三臂的「混合窗 FPR 92.6%」在分层列线复核（verify0_e5b_strata_confound.py）
下被判可解释（纯/混两分层均为 loaded 主导，Δ=2.2pp），但 2.2pp 残差仍可能驱动部分差异。
本脚本在**混合窗内部**按窗 purity（窗内主模式占比；越低 = 切换越频繁）分 5 个分位箱，
检验分数与 FPR@θ 是否随切换密度单调变化。

分数文件字段（实测）：s_te_mixed / purity_te_mixed / s_te_pure / purity_te_pure / s_val_pure / meta
——**不含窗索引**，故不能用 state 序列回连；purity 为原生逐窗量，直接可用。

判据（运行前固定）
------------------
Spearman ρ(purity, score) 在混合窗内：
  ρ <= -0.80 且分箱均值单调递减 → SWITCH_DOSE：「切换越频繁分数越高」成立，瞬态解释坐实
  |ρ| < 0.30                    → NO_GRADIENT：梯度不存在，E5 机制表述须退到弱形式
  其余                          → WEAK_GRADIENT

用法（服务器侧）：/root/miniconda3/bin/python verify0_e5_switch_density_grad.py
"""
import json, glob
import numpy as np

ARMS = {"m0": "/root/autodl-tmp/logs_results/e5_sd_m0_s42.npz",
        "m1": "/root/autodl-tmp/logs_results/e5_sd_m1_s42.npz",
        "m2": "/root/autodl-tmp/logs_results/e5_sd_m2_s42.npz"}
THETA = {"m0": "/root/autodl-tmp/logs_results/e5_m0_seed42.json",
         "m1": "/root/autodl-tmp/logs_results/e5_m1_seed42.json",
         "m2": "/root/autodl-tmp/logs_results/e5_m2fix_seed42.json"}
OUT = "/root/autodl-tmp/logs_results/verify0_e5_switch_density_grad.json"


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den else float("nan")


def main():
    rep = {"arms": {}, "note": "purity = 窗内主模式占比；mixed 定义为 purity<0.999 的窗"}
    for arm, fp in ARMS.items():
        d = np.load(fp, allow_pickle=True)
        if "s_te_mixed" not in d.files:
            rep["arms"][arm] = {"error": f"missing s_te_mixed, has {list(d.files)}"}
            continue
        s = np.asarray(d["s_te_mixed"], float)
        p = np.asarray(d["purity_te_mixed"], float)
        theta = None
        try:
            theta = float(json.load(open(THETA[arm], encoding="utf-8"))["theta"])
        except Exception:
            pass
        q = np.quantile(p, [0, .2, .4, .6, .8, 1.0])
        bins = np.clip(np.digitize(p, q[1:-1]), 0, 4)
        rows = []
        for b in range(5):
            sel = bins == b
            rows.append({
                "n": int(sel.sum()),
                "purity_med": float(np.median(p[sel])) if sel.any() else None,
                "score_mean": float(s[sel].mean()) if sel.any() else None,
                "fpr_at_theta": (float((s[sel] > theta).mean()) if (sel.any() and theta) else None),
            })
        rho = spearman(p, s)
        means = [r["score_mean"] for r in rows]
        mono_dec = all(means[i] >= means[i + 1] for i in range(4))
        rep["arms"][arm] = {
            "n_mixed": int(len(s)), "theta": theta,
            "purity_quantiles": [float(x) for x in q],
            "bins_low_to_high_purity": rows,
            "spearman_rho_purity_score": rho,
            "monotone_decreasing": bool(mono_dec),
            "verdict": ("SWITCH_DOSE" if (rho <= -0.80 and mono_dec) else
                        "NO_GRADIENT" if abs(rho) < 0.30 else "WEAK_GRADIENT"),
        }
    vs = [rep["arms"][a].get("verdict") for a in rep["arms"]]
    rep["overall"] = ("SWITCH_DOSE_CONFIRMED: 三臂皆『纯度越低分数越高』单调 → 混合窗惩罚可归因于切换密度"
                      if all(v == "SWITCH_DOSE" for v in vs) else
                      "SPLIT_VERDICT: " + ", ".join(f"{a}={rep['arms'][a].get('verdict')}" for a in rep["arms"]))
    json.dump(rep, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(f"\n[OK] -> {OUT}")


if __name__ == "__main__":
    main()
