#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify0_aucoff_fix: 量化并修正 FD00x 逐机组 AUC 的 1/n_neg 系统偏移。

缺陷：f2c_g6g7.py / f2c_g_arms.py / verify0_condnorm_main.py 等使用的
      def rank_auc(s, l):
          r = np.argsort(np.argsort(s))      # <-- 0-based 秩
          return (r[l==1].sum() - n1*(n1+1)/2) / (n1*(len(l)-n1))
      1-based 公式配 0-based 秩 → 结果 = AUC_true − 1/n0（n0 = 该机组负窗数）。
影响：FD00x 每机组约 4–6 窗（n0≈4–5）→ 偏移约 −0.20~−0.25；DS02 n0≈2500 → 可忽略。
本脚本不重训、不用分数，仅用窗口构造规则重建每机组 n0，再离线还原真值：
      AUC_true = json 值 + 1/n0
"""
import os
import json
import numpy as np
import statistics as st

LR = "/root/autodl-tmp/logs_results"
DATA = "/root/autodl-tmp/data/C-MAPSS"
OUT = os.path.join(LR, "verify0_aucoff_fix.json")
W = 30
STR = 30
POS_START = 0.7          # y=1 从 70% 处开始（f2c_g6g7.py 冻结口径）
TRAIN_FRAC = 0.65        # engine_disjoint_65_35
SEEDS = (42, 123, 456, 789, 2024)
PATS = {
    "G1": "f2c_G1_mean_{ds}_s{s}.json",
    "G5": "f2c_G5_freq_{ds}_s{s}.json",
    "G6": "t1_G6_concat_{ds}_s{s}.json",
    "G7": "t1_G7_meanstd_{ds}_s{s}.json",
}


def unit_windows(ds):
    """按冻结规则重建每个测试机组的 (n_pos, n_neg)。"""
    path = os.path.join(DATA, "train_%s.txt" % ds.upper())
    order, lens = [], {}
    with open(path) as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 26:
                continue
            e = int(p[0])
            if e not in lens:
                order.append(e)
                lens[e] = 0
            lens[e] += 1
    n_tr = int(len(order) * TRAIN_FRAC)
    test_units = order[n_tr:]
    out = {}
    for u in test_units:
        n = lens[u]
        y = np.zeros(n, dtype=int)
        y[int(n * POS_START):] = 1
        npos = nneg = 0
        for t in range(W - 1, n, STR):
            lab = 1 if y[t - W + 1:t + 1].sum() > W // 2 else 0
            if lab:
                npos += 1
            else:
                nneg += 1
        out[u] = {"n_win": npos + nneg, "n_pos": npos, "n_neg": nneg,
                  "bias": (1.0 / nneg) if nneg > 0 else 0.0}
    return out, len(order), n_tr


def main():
    rep = {"experiment": "FD00x 逐机组 AUC 的 1/n_neg 偏移量化与还原",
           "bug": "rank_auc 用 0-based 秩套 1-based 公式 → 返回 AUC_true − 1/n0",
           "reconstruction": {"W": W, "STR": STR, "pos_start": POS_START, "train_frac": TRAIN_FRAC},
           "datasets": {}}
    for ds in ("fd002", "fd004"):
        uw, n_units, n_tr = unit_windows(ds)
        biases = [v["bias"] for v in uw.values() if v["n_neg"] > 0]
        rep["datasets"][ds] = {
            "n_units_total": n_units, "n_train_units": n_tr, "n_test_units": len(uw),
            "windows_per_unit": {"mean": round(st.mean([v["n_win"] for v in uw.values()]), 2),
                                 "min": min(v["n_win"] for v in uw.values()),
                                 "max": max(v["n_win"] for v in uw.values())},
            "n_neg_per_unit": {"mean": round(st.mean([v["n_neg"] for v in uw.values()]), 2),
                               "min": min(v["n_neg"] for v in uw.values()),
                               "max": max(v["n_neg"] for v in uw.values())},
            "offset_1_over_n0": {"mean": round(st.mean(biases), 4),
                                 "min": round(min(biases), 4), "max": round(max(biases), 4)},
            "arms": {},
        }
        for arm, pat in PATS.items():
            rows = []
            for s in SEEDS:
                p = os.path.join(LR, pat.format(ds=ds, s=s))
                if not os.path.exists(p):
                    continue
                d = json.load(open(p, encoding="utf-8"))
                pu = d.get("per_unit_auc") or {}
                old, new = [], []
                for k, v in pu.items():
                    if v is None:
                        continue
                    u = int(k)
                    if u not in uw or uw[u]["n_neg"] == 0:
                        continue
                    old.append(float(v))
                    new.append(float(v) + uw[u]["bias"])
                if not old:
                    continue
                tf = d.get("threshold_free", {})
                rows.append({
                    "seed": s,
                    "auc_eq_reported": round(st.mean(old), 4),
                    "auc_eq_corrected": round(st.mean(new), 4),
                    "bias_mean": round(st.mean(new) - st.mean(old), 4),
                    "auc_pooled_reported": tf.get("auc_pooled_DO_NOT_REPORT"),
                    "n_units": len(old),
                })
            if rows:
                rep["datasets"][ds]["arms"][arm] = {
                    "per_seed": rows,
                    "auc_eq_reported_mean": round(st.mean([r["auc_eq_reported"] for r in rows]), 4),
                    "auc_eq_corrected_mean": round(st.mean([r["auc_eq_corrected"] for r in rows]), 4),
                    "bias_mean": round(st.mean([r["bias_mean"] for r in rows]), 4),
                }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    for ds, r in rep["datasets"].items():
        print("== %s  test_units=%d  windows/unit=%.1f  n_neg/unit=%.2f  offset=%.4f" % (
            ds, r["n_test_units"], r["windows_per_unit"]["mean"],
            r["n_neg_per_unit"]["mean"], r["offset_1_over_n0"]["mean"]))
        for arm, a in r["arms"].items():
            print("   %-3s auc_eq %.4f -> %.4f  (bias %+.4f, %d seeds)" % (
                arm, a["auc_eq_reported_mean"], a["auc_eq_corrected_mean"],
                a["bias_mean"], len(a["per_seed"])))
    print("OUT:", OUT)


if __name__ == "__main__":
    main()
