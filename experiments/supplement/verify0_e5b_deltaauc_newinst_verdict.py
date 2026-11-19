#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify0_e5b_deltaauc_newinst_verdict.py  (zero-GPU, 只读本地 npz)

E5b m2 臂「注入检出塌缩」是否为纯 θ 伪影：用 θ 无关的 ΔAUC 做跨实例成对判定。

数据
----
四个 diag 分数 npz（verify0_e5b_m2_diag_m2_*），每个含
  s_p (652 测试纯窗) / s_m (7749 测试混窗) / inj_<ch> (200 注入窗 × 7 通道)
normal = s_p ∪ s_m（n=8401，与 06:57 口径一致）

定义（θ 与分数尺度均不参与）
--------------------------
  AUC_c      = P(score_inj_c > score_normal)
  ΔAUC_c     = AUC_c - 0.5
  ΔΔAUC      = ΔAUC(重训实例) - ΔAUC(原实例)

预注册判据（与 verify0_e5b_deltaauc_newinst.py 一致）
  max|ΔΔAUC| < 0.01          -> THETA_ARTIFACT_CONFIRMED（塌缩纯属 θ 档位，定稿）
  max|ΔΔAUC| > 0.02          -> SEPARATION_DRIFT（分离能力随实例漂移，「纯 θ 伪影」翻转）
  介于两者                    -> GREY_ZONE（按通道报，禁单值定稿）
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

CH = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
PAIRS = {"s123": ("verify0_e5b_m2_diag_m2_s123_scores.npz",
                  "verify0_e5b_m2_diag_m2_s123_retrain_scores.npz"),
         "s456": ("verify0_e5b_m2_diag_m2_s456_scores.npz",
                  "verify0_e5b_m2_diag_m2_s456_retrain_scores.npz")}
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "verify0_e5b_deltaauc_newinst.json")


def delta_auc(path):
    z = np.load(path, allow_pickle=True)
    normal = np.concatenate([z["s_p"], z["s_m"]])
    out = {}
    for c in CH:
        inj = z["inj_" + c]
        y = np.r_[np.ones(inj.size), np.zeros(normal.size)]
        s = np.r_[inj, normal]
        out[c] = float(roc_auc_score(y, s)) - 0.5
    return out, int(normal.size), int(z["s_p"].size), int(z["s_m"].size)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    res = {"purpose": "E5b m2 塌缩＝θ 伪影 vs 表示层漂移（θ 无关 ΔAUC 成对判定）",
           "generated_by": "verify0_e5b_deltaauc_newinst_verdict.py (zero-GPU)",
           "pairs": {}, "max_abs_dd": 0.0, "max_abs_mean_dd": 0.0}
    for seed, (fo, fr) in PAIRS.items():
        ao, n, np_, nm = delta_auc(os.path.join(root, fo))
        ar, _, _, _ = delta_auc(os.path.join(root, fr))
        per = {c: {"orig": round(ao[c], 4), "retrain": round(ar[c], 4),
                   "dd": round(ar[c] - ao[c], 4)} for c in CH}
        mo, mr = np.mean([ao[c] for c in CH]), np.mean([ar[c] for c in CH])
        mx = max(abs(v["dd"]) for v in per.values())
        res["max_abs_dd"] = max(res["max_abs_dd"], mx)
        res["max_abs_mean_dd"] = max(res["max_abs_mean_dd"], abs(float(mr - mo)))
        res["pairs"][seed] = {
            "n_normal": n, "n_pure": np_, "n_mixed": nm,
            "mean_dAUC_orig": round(float(mo), 4),
            "mean_dAUC_retrain": round(float(mr), 4),
            "mean_dd": round(float(mr - mo), 4),
            "max_abs_per_channel_dd": round(float(mx), 4),
            "per_channel": per,
        }
    # 主判据取臂级均值 ΔΔAUC（与预注册文本一致）；通道级仅作次级披露
    res["verdict"] = ("THETA_ARTIFACT_CONFIRMED" if res["max_abs_mean_dd"] < 0.01
                      else "SEPARATION_DRIFT" if res["max_abs_mean_dd"] > 0.02 else "GREY_ZONE")
    res["secondary_flags"] = sorted(
        [{"seed": s, "channel": c, "dd": v["dd"]}
         for s, sv in res["pairs"].items() for c, v in sv["per_channel"].items()
         if abs(v["dd"]) > 0.01],
        key=lambda x: -abs(x["dd"]))
    res["caveats"] = [
        "ΔAUC 为全测试正常集池化（纯窗 652 ∪ 混窗 7749），未分模式；E5b 纯/混与运行模式高度列线，此量不用于模式对比",
        "注入窗仅 200/通道，AUC 抽样误差约 ±0.02 量级，故判据设在 0.01/0.02 双阈值",
        "重训实例与原实例共用 seed 标签但为独立训练（见 identity_verdict，m2 两 run 均 NEW_INSTANCE）",
    ]
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for seed, v in res["pairs"].items():
        print("%s meanΔAUC orig=%.4f retrain=%.4f ΔΔ=%.4f max|ch|=%.4f"
              % (seed, v["mean_dAUC_orig"], v["mean_dAUC_retrain"], v["mean_dd"],
                 v["max_abs_per_channel_dd"]))
    print("verdict:", res["verdict"])
    print("->", OUT)


if __name__ == "__main__":
    main()
