# -*- coding: utf-8 -*-
"""verify0_recompute_paper5.py — E3 六臂「论文五项目综合分」统一重算

背景（2026-11-13 12:50 发现）：
  verify0_condnorm_ds02_fixed.py 内部写出的 composite_5 /
  日志「综合5」使用的是 (auc_late+auc_full+F1+acc+(1-FPR))/5，
  与论文口径 (F1 + PR-AUC + AUC_late + Precision + (1-FPR))/5 不同。
  直接引用 JSON 或日志会系统性低估 0.04~0.05，禁止用于论文表格。

本脚本：
  1) 从 e3_<arm>_seed<k>_fixed99.json 取 primary_fixed 的 F1/Prec/FPR/AUC_late；
  2) 从同名 raw_scores_*.npz 用 average_precision_score 重算 PR-AUC（混合窗池化）；
  3) 输出论文五项目综合分，并与零能力下限 (1.5+p)/5 对比。

用法：
  python verify0_recompute_paper5.py --dir /root/autodl-tmp/logs_results/E3_工况处理四臂
"""
import argparse, glob, json, os, re
import numpy as np
from sklearn.metrics import average_precision_score

ARMS = ["A_none", "B_corrected", "D_film", "D_shuf", "D_const"]


def pr_auc_of(npz_path):
    z = np.load(npz_path, allow_pickle=True)
    s_list, y_list = [], []
    for k in z.files:
        if not k.startswith("scores_"):
            continue
        u = k.split("_")[1]
        s_list.append(z[k])
        y_list.append(z["labels_" + u].astype(int))
    s = np.concatenate(s_list)
    y = np.concatenate(y_list)
    return float(average_precision_score(y, s)), int(y.sum()), int((1 - y).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/root/autodl-tmp/logs_results/E3_工况处理四臂")
    args = ap.parse_args()

    out = {}
    p = None
    for arm in ARMS:
        rows = []
        for jf in sorted(glob.glob(os.path.join(args.dir, f"e3_{arm}_seed*_fixed99.json"))):
            d = json.load(open(jf, encoding="utf-8"))
            m = d["primary_fixed"]
            npz = os.path.join(args.dir, os.path.basename(jf)
                               .replace("e3_", "raw_scores_").replace(".json", ".npz"))
            if not os.path.exists(npz):
                rows.append(dict(seed=d["seed"], paper5=None, note="npz missing"))
                continue
            pr, npos, nneg = pr_auc_of(npz)
            c5 = (m["f1"] + pr + m["auc_late"] + m["prec"] + (1 - m["fpr"])) / 5.0
            rows.append(dict(seed=d["seed"], f1=m["f1"], pr_auc=pr, auc_late=m["auc_late"],
                             prec=m["prec"], fpr=m["fpr"], paper5=c5,
                             legacy_composite_5=m.get("composite_5")))
            p = npos / (npos + nneg)
        vals = [r["paper5"] for r in rows if r.get("paper5") is not None]
        agg = {}
        if vals and p is not None:
            agg = dict(n=len(vals), mean=float(np.mean(vals)),
                       sd=float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
                       zero_floor=(1.5 + p) / 5.0, prevalence=p)
        out[arm] = dict(runs=rows, agg=agg)
        if agg:
            print("%-12s n=%d  paper5 = %.4f +- %.4f  (零能力下限 %.4f, p=%.4f)"
                  % (arm, agg["n"], agg["mean"], agg["sd"], agg["zero_floor"], p))

    dst = os.path.join(args.dir, "paper5_recomputed.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved:", dst)


if __name__ == "__main__":
    main()
