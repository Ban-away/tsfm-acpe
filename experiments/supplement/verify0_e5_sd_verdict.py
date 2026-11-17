# -*- coding: utf-8 -*-
"""verify0_e5_sd_verdict.py — E5 三臂逐窗分数的阈值档位敏感性（零算力，读 npz）"""
import json, glob, os
import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项"
rows = {}
for a in ("m0", "m1", "m2"):
    f = os.path.join(RES, f"e5_sd_{a}_s42.npz")
    if not os.path.exists(f):
        print(f"[MISS] {a}")
        continue
    z = np.load(f, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    rows[a] = (z, meta)

print(f"{'arm':<4} {'档位':<5} {'θ':>10} {'FPR_pure':>9} {'FPR_mixed':>10} {'比值':>7}")
for a, (z, meta) in rows.items():
    for q in ("P90", "P95", "P99"):
        t = meta["thresholds"][q]
        print(f"{a:<4} {q:<5} {t['theta']:>10.5f} {t['fpr_pure']*100:>8.2f}% {t['fpr_mixed']*100:>9.2f}% {t['ratio_fpr']:>7.2f}")

# 三臂对同一档位的横向比较（同一档位 = 各自 val 纯窗的同一分位）
print("\n=== 同档位横向（各臂自身 val 纯窗分位）===")
for q in ("P90", "P95", "P99"):
    line = [f"{q}:"]
    for a in ("m0", "m1", "m2"):
        if a in rows:
            t = rows[a][1]["thresholds"][q]
            line.append(f"{a} pure {t['fpr_pure']*100:.2f}% / mixed {t['fpr_mixed']*100:.2f}%")
    print("  ".join(line))

# 绝对分位的稳健性：在**同一绝对 θ**（取 m0 的 P99）下比较三臂（跨臂同尺度比较）
m0 = rows.get("m0")
if m0:
    th = m0[1]["thresholds"]["P99"]["theta"]
    print(f"\n=== 同一绝对阈值 θ={th:.5f}（= m0 P99）下的三臂 ===")
    for a, (z, meta) in rows.items():
        sp, sm = z["s_te_pure"], z["s_te_mixed"]
        d = {"fpr_pure": float((sp > th).mean()), "fpr_mixed": float((sm > th).mean()),
             "mean_pure": float(sp.mean()), "mean_mixed": float(sm.mean())}
        print(f"  {a}: FPR pure {d['fpr_pure']*100:.2f}% mixed {d['fpr_mixed']*100:.2f}%  "
              f"mean pure {d['mean_pure']:.5f} mixed {d['mean_mixed']:.5f}  "
              f"比值 {d['mean_mixed']/d['mean_pure']:.2f}")
        meta["abs_theta_compare"] = d
